"""
Telco Customer Churn (46-Column California Extended Schema) — Production ML Pipeline
===================================================================================
Hedef Şema (7043 x 46):
    - Kimlik: Customer ID
    - Hedef: Churn Value (0/1)
    - Post-Event Leakage (Otomatik Temizlenir): Churn Category, Churn Reason,
      Churn Label, Churn Score, Customer Status, Churn Status + Tekil-Özellik AUC >= 0.96
    - Yapısal Eksikler & MNAR: Offer (NaN -> 'No_Offer'), Internet Type (NaN -> 'No_Internet'),
      Customer Satisfaction (yanıt bayrağı + sızıntı/proxy denetimi + --drop-satisfaction ablasyonu)
    - Coğrafi & Yüksek Kardinalite: Zip Code kategorik zorlaması, Lat/Lon -> LA/SF Haversine
      mesafesi, düşük kardinaliteye OneHotEncoder, yüksek kardinaliteye TargetEncoder / FrequencyEncoder
    - Alan (Domain) Özellik Mühendisliği: Pipeline içinde sızıntısız TelcoDomainFeatureEngineer
    - Değerlendirme: ROC-AUC, PR-AUC, Brier, KS-Stat, Lift@10%/20%, OOF F1/Maliyet eşikleri
      ve CLTV tabanlı beklenen net elde tutma kârı (Expected Retention ROI).

Kullanım:
    python telco_churn_pipeline.py --data-path telco_churn_data.csv
    python telco_churn_pipeline.py --data-path telco_churn_data.csv --drop-satisfaction
    python telco_churn_pipeline.py --data-path telco_churn_data.csv --retention-cost 120 --save-rate 0.30
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Headless ortamlarda güvenli grafik üretimi
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Scikit-learn >= 1.3 TargetEncoder desteği (eski sürümlerde yerleşik FrequencyEncoder fallback)
try:
    from sklearn.preprocessing import TargetEncoder  # type: ignore

    HAS_SKLEARN_TARGET_ENCODER = True
except ImportError:
    HAS_SKLEARN_TARGET_ENCODER = False

# Opsiyonel Gradient Boosting kütüphaneleri
try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier  # type: ignore

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# 1. LOGGING & ÖZEL İSTİSNALAR
# =============================================================================


class DataValidationError(Exception):
    """Şema, hedef sütun veya veri bütünlüğü ihlallerinde fırlatılır."""


def setup_logger(name: str = "telco_churn_ml", level: int = logging.INFO) -> logging.Logger:
    """Yapılandırılmış, zaman damgalı konsol logger'ı oluşturur."""
    log = logging.getLogger(name)
    log.setLevel(level)
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        log.addHandler(handler)
    return log


logger = setup_logger()


# =============================================================================
# 2. KONFİGÜRASYON KATMANI
# =============================================================================


@dataclass(frozen=True)
class PipelineConfig:
    """Tüm ML pipeline parametrelerini tek, değiştirilemez bir yapı altında toplar."""

    data_path: Path = Path("telco_churn_data.csv")
    artifacts_dir: Path = Path("artifacts")
    target_col: Optional[str] = None
    expected_rows: int = 7043
    expected_cols: int = 46
    test_size: float = 0.20
    cv_folds: int = 5
    random_state: int = 42
    primary_metric: str = "roc_auc"
    tune_top_k: int = 2
    n_iter_search: int = 20
    enable_calibration: bool = True
    drop_satisfaction: bool = False  # Ablasyon testi: Customer Satisfaction olmadan eğit
    high_cardinality_threshold: int = 15

    # Sızıntı (Leakage) Denetim Eşikleri
    leakage_single_feature_auc: float = 0.96
    proxy_warning_auc: float = 0.85

    # İş Maliyeti & CLTV Retention ROI Parametreleri
    fn_cost: float = 5.0
    fp_cost: float = 1.0
    retention_offer_cost: float = 150.0  # Müşteri başına kampanya/indirim maliyeti ($)
    retention_save_rate: float = 0.30    # Hedeflenen gerçek churn müşterisini elde tutma oranı
    cltv_realization_factor: float = 0.25  # CLTV'nin elde tutma ile kurtarılan net marj çarpanı

    # Bilinen Kimlik, Sabit/Redundant ve Post-Event Leakage Sütunları (IBM Telco 46-col)
    id_columns: Tuple[str, ...] = (
        "Customer ID",
        "customerID",
        "CustomerID",
        "customer_id",
        "id",
        "ID",
        "Unnamed: 0",
    )
    known_leakage_columns: Tuple[str, ...] = (
        "Churn Category",
        "Churn Reason",
        "Churn Label",
        "Churn Score",
        "Customer Status",
        "Churn Status",
        "Churn_Category",
        "Churn_Reason",
        "Churn_Label",
        "Churn_Score",
        "Customer_Status",
    )
    redundant_geo_columns: Tuple[str, ...] = (
        "Lat Long",
        "LatLong",
        "Quarter",
    )
    force_categorical_columns: Tuple[str, ...] = (
        "Zip Code",
        "ZipCode",
        "zip_code",
    )
    satisfaction_columns: Tuple[str, ...] = (
        "Customer Satisfaction",
        "Satisfaction Score",
        "Customer_Satisfaction",
    )
    candidate_target_names: Tuple[str, ...] = field(
        default=(
            "Churn Value",
            "Churn_Value",
            "Churn",
            "churn",
            "Churn_Yes",
            "Target",
            "Exited",
        )
    )


# =============================================================================
# 3. SIZINTISIZ ÖZEL TRANSFORMER'LAR (DOMAIN FE + DYNAMIC PREPROCESSOR)
# =============================================================================


def _supports_param(estimator_cls: type, param_name: str) -> bool:
    """Scikit-learn sürüm uyumluluğu için __init__ parametresi kontrolü."""
    return param_name in inspect.signature(estimator_cls.__init__).parameters


def _haversine_km(
    lat: pd.Series, lon: pd.Series, ref_lat: float, ref_lon: float
) -> np.ndarray:
    """Koordinat çiftlerinden referans noktasına kuş uçuşu mesafeyi (km) hesaplar."""
    earth_radius_km = 6371.0
    lat_rad = np.radians(pd.to_numeric(lat, errors="coerce").to_numpy(dtype=float))
    lon_rad = np.radians(pd.to_numeric(lon, errors="coerce").to_numpy(dtype=float))
    ref_lat_rad = np.radians(ref_lat)
    ref_lon_rad = np.radians(ref_lon)

    dlat = lat_rad - ref_lat_rad
    dlon = lon_rad - ref_lon_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(ref_lat_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_km * c


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Scikit-learn < 1.3 ortamları için sızıntısız yüksek kardinaliteli kategorik kodlayıcı.
    Eğitim fold'undaki kategori frekans oranlarını öğrenir; bilinmeyen kategorileri 0.0 kodlar.
    """

    def __init__(self) -> None:
        self.freq_maps_: List[Dict[Any, float]] = []

    def fit(self, X: Any, y: Any = None) -> "FrequencyEncoder":
        X_df = pd.DataFrame(X)
        self.freq_maps_ = []
        n_rows = max(len(X_df), 1)
        for col in X_df.columns:
            counts = X_df[col].astype(str).value_counts(dropna=False)
            self.freq_maps_.append((counts / n_rows).to_dict())
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_df = pd.DataFrame(X)
        encoded_cols = []
        for idx, col in enumerate(X_df.columns):
            fmap = self.freq_maps_[idx]
            encoded_cols.append(X_df[col].astype(str).map(fmap).fillna(0.0).to_numpy(dtype=float))
        return np.column_stack(encoded_cols) if encoded_cols else np.empty((len(X_df), 0))


class TelcoDomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    46 sütunlu IBM California Telco şeması için sızıntısız (stateless / row-wise)
    alan (domain) özellik mühendisliği ve yapısal eksik veri düzeltmesi.

    Pipeline içinde yer aldığı için CV fold'ları, test seti ve üretim tahminlemesinde
    birebir aynı dönüşümleri garanti eder.
    """

    ADDON_COLUMNS = (
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Device Protection",
        "Premium Tech Support",
        "Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Multiple Lines",
    )

    def __init__(self, force_categorical_columns: Tuple[str, ...] = ("Zip Code",)) -> None:
        self.force_categorical_columns = force_categorical_columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TelcoDomainFeatureEngineer":
        return self

    @staticmethod
    def _find_col(df: pd.DataFrame, candidates: Tuple[str, ...]) -> Optional[str]:
        for name in candidates:
            if name in df.columns:
                return name
        return None

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Zip Code gibi sayısal görünen kategorik kodları string'e zorla
        for col in self.force_categorical_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(r"\.0$", "", regex=True)

        # 2. Yapısal (Structural) NaN temizliği: rastgele eksik olmayan iş anlamlı NaN'lar
        if "Offer" in df.columns:
            df["has_offer"] = df["Offer"].notna().astype(np.int8)
            df["Offer"] = df["Offer"].fillna("No_Offer").astype(str)

        if "Internet Type" in df.columns:
            df["Internet Type"] = df["Internet Type"].fillna("No_Internet").astype(str)

        # 3. MNAR (Missing Not At Random) Bayrağı: Customer Satisfaction yanıt durumu
        sat_col = self._find_col(df, ("Customer Satisfaction", "Satisfaction Score"))
        if sat_col is not None:
            df["satisfaction_survey_responded"] = df[sat_col].notna().astype(np.int8)

        # 4. Hizmet Etkileşimi, Şikayet Yoğunluğu ve Müşteri Yaşam Döngüsü Özellikleri
        tenure_col = self._find_col(df, ("Tenure in Months", "Tenure", "tenure"))
        tenure = (
            pd.to_numeric(df[tenure_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            if tenure_col is not None
            else None
        )

        if tenure is not None:
            df["is_early_tenure_6m"] = (tenure <= 6).astype(np.int8)
            df["log_tenure_months"] = np.log1p(tenure)

        svc_req_col = self._find_col(df, ("Total Customer Svc Requests",))
        issues_col = self._find_col(df, ("Product/Service Issues Reported",))

        if svc_req_col is not None:
            svc_req = pd.to_numeric(df[svc_req_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            if tenure is not None:
                df["svc_requests_per_month"] = svc_req / (tenure + 1.0)
            if issues_col is not None:
                issues = pd.to_numeric(df[issues_col], errors="coerce").fillna(0.0).clip(lower=0.0)
                df["has_reported_issue"] = (issues > 0).astype(np.int8)
                df["issue_to_request_ratio"] = issues / (svc_req + 1.0)

        # 5. Referans / Sadakat Hızı
        ref_col = self._find_col(df, ("Number of Referrals",))
        if ref_col is not None and tenure is not None:
            refs = pd.to_numeric(df[ref_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            df["referrals_per_tenure_year"] = refs / ((tenure / 12.0) + 0.25)

        # 6. Ürün Yapışkanlığı (Product Stickiness): Aktif Ek Hizmet Sayısı
        present_addons = [c for c in self.ADDON_COLUMNS if c in df.columns]
        if present_addons:
            addon_count = np.zeros(len(df), dtype=np.int16)
            for col in present_addons:
                vals = df[col].astype(str).str.strip().str.lower()
                addon_count += vals.isin({"yes", "1", "true"}).to_numpy(dtype=np.int16)
            df["active_addon_count"] = addon_count

        # 7. Finansal & Gelir Dinamikleri (Varsa: Monthly Charge, Total Revenue, Refunds, Extra Data, CLTV)
        monthly_col = self._find_col(df, ("Monthly Charge", "Monthly Charges", "MonthlyCharges"))
        rev_col = self._find_col(df, ("Total Revenue", "Total Charges", "TotalCharges"))
        refund_col = self._find_col(df, ("Total Refunds",))
        extra_data_col = self._find_col(df, ("Total Extra Data Charges",))
        long_dist_col = self._find_col(df, ("Avg Monthly Long Distance Charges",))

        if rev_col is not None and tenure is not None:
            total_rev = pd.to_numeric(df[rev_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            avg_rev_per_month = total_rev / (tenure + 1.0)
            df["avg_revenue_per_month"] = avg_rev_per_month

            if monthly_col is not None:
                monthly_chg = pd.to_numeric(df[monthly_col], errors="coerce").fillna(0.0)
                # Güncel fatura / tarihsel ortalama oranı (>1 ise son dönemde fiyat artışı/ek ücret)
                df["monthly_to_hist_rev_ratio"] = monthly_chg / (avg_rev_per_month + 1.0)

            if refund_col is not None:
                refunds = pd.to_numeric(df[refund_col], errors="coerce").fillna(0.0).clip(lower=0.0)
                df["has_refund"] = (refunds > 0).astype(np.int8)
                df["refund_to_revenue_ratio"] = refunds / (total_rev + 1.0)

            if extra_data_col is not None:
                extra = pd.to_numeric(df[extra_data_col], errors="coerce").fillna(0.0).clip(lower=0.0)
                df["has_extra_data_charge"] = (extra > 0).astype(np.int8)
                df["extra_data_to_revenue_ratio"] = extra / (total_rev + 1.0)

        if long_dist_col is not None:
            ld = pd.to_numeric(df[long_dist_col], errors="coerce").fillna(0.0)
            df["has_long_distance_usage"] = (ld > 0).astype(np.int8)

        if "CLTV" in df.columns and tenure is not None:
            cltv = pd.to_numeric(df["CLTV"], errors="coerce").fillna(0.0)
            df["cltv_per_tenure_month"] = cltv / (tenure + 1.0)

        # 8. Coğrafi & Demografik Yoğunluk Özellikleri (California Metro Uzaklıkları)
        if "Population" in df.columns:
            pop = pd.to_numeric(df["Population"], errors="coerce").fillna(0.0).clip(lower=0.0)
            df["log_population"] = np.log1p(pop)

        if "Latitude" in df.columns and "Longitude" in df.columns:
            # Los Angeles (34.0522, -118.2437) ve San Francisco (37.7749, -122.4194)
            df["dist_to_la_km"] = _haversine_km(df["Latitude"], df["Longitude"], 34.0522, -118.2437)
            df["dist_to_sf_km"] = _haversine_km(df["Latitude"], df["Longitude"], 37.7749, -122.4194)
            df["min_dist_major_metro_km"] = np.minimum(df["dist_to_la_km"], df["dist_to_sf_km"])

        # Boolean sütunları 0/1 int8 tipine standardize et
        bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
        if bool_cols:
            df[bool_cols] = df[bool_cols].astype(np.int8)

        return df


class DynamicTelcoPreprocessor(BaseEstimator, TransformerMixin):
    """
    Domain özellik mühendisliği SONRASINDA oluşan sütun tiplerini otomatik sınıflandırır:
        - Sürekli sayısal: Median Imputer + opsiyonel StandardScaler
        - İkili sayısal (0/1): Most-Frequent Imputer (ölçeklenmez)
        - Düşük kardinaliteli kategorik (<= threshold): Most-Frequent + OneHotEncoder
        - Yüksek kardinaliteli kategorik (> threshold, örn. City, Zip Code):
          Most-Frequent + TargetEncoder (sklearn >= 1.3) veya FrequencyEncoder
    """

    def __init__(
        self,
        scale_continuous: bool = True,
        high_cardinality_threshold: int = 15,
        random_state: int = 42,
    ) -> None:
        self.scale_continuous = scale_continuous
        self.high_cardinality_threshold = high_cardinality_threshold
        self.random_state = random_state
        self.column_transformer_: Optional[ColumnTransformer] = None
        self.feature_groups_: Dict[str, List[str]] = {}

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DynamicTelcoPreprocessor":
        continuous_cols: List[str] = []
        binary_cols: List[str] = []
        low_card_cat: List[str] = []
        high_card_cat: List[str] = []

        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                non_null = set(X[col].dropna().unique())
                if non_null.issubset({0, 1, 0.0, 1.0}):
                    binary_cols.append(col)
                else:
                    continuous_cols.append(col)
            else:
                n_unique = int(X[col].nunique(dropna=True))
                if n_unique <= self.high_cardinality_threshold:
                    low_card_cat.append(col)
                else:
                    high_card_cat.append(col)

        self.feature_groups_ = {
            "continuous_numeric": continuous_cols,
            "binary_numeric": binary_cols,
            "low_cardinality_categorical": low_card_cat,
            "high_cardinality_categorical": high_card_cat,
        }

        transformers: List[Tuple[str, Any, List[str]]] = []

        if continuous_cols:
            steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
            if self.scale_continuous:
                steps.append(("scaler", StandardScaler()))
            transformers.append(("cont_num", Pipeline(steps=steps), continuous_cols))

        if binary_cols:
            transformers.append(
                (
                    "bin_num",
                    Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]),
                    binary_cols,
                )
            )

        if low_card_cat:
            ohe_kwargs: Dict[str, Any] = {"handle_unknown": "ignore"}
            if _supports_param(OneHotEncoder, "sparse_output"):
                ohe_kwargs["sparse_output"] = False
            else:
                ohe_kwargs["sparse"] = False
            transformers.append(
                (
                    "low_cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(**ohe_kwargs)),
                        ]
                    ),
                    low_card_cat,
                )
            )

        if high_card_cat:
            if HAS_SKLEARN_TARGET_ENCODER and y is not None:
                hc_encoder: Any = TargetEncoder(
                    smooth="auto",
                    cv=5,
                    random_state=self.random_state,
                )
            else:
                hc_encoder = FrequencyEncoder()

            hc_steps: List[Tuple[str, Any]] = [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", hc_encoder),
            ]
            if self.scale_continuous:
                hc_steps.append(("scaler", StandardScaler()))
            transformers.append(("high_cat", Pipeline(steps=hc_steps), high_card_cat))

        self.column_transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )
        self.column_transformer_.fit(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.column_transformer_ is None:
            raise RuntimeError("DynamicTelcoPreprocessor henüz fit edilmedi.")
        return self.column_transformer_.transform(X)


# =============================================================================
# 4. VERİ KALİTE VE SIZINTI DENETÇİSİ (DATA QUALITY & LEAKAGE AUDITOR)
# =============================================================================


class TelcoDataManager:
    """
    46 sütunlu IBM Telco verisini yükler, eksik değer yapısını denetler,
    hem bilinen hem de istatistiksel olarak tespit edilen (tekil-özellik AUC >= 0.96)
    post-event leakage sütunlarını temizler ve detaylı kalite raporu üretir.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.dropped_columns: Dict[str, List[str]] = {
            "id_columns": [],
            "redundant_geo_columns": [],
            "constant_columns": [],
            "known_leakage_columns": [],
            "detected_leakage_columns": [],
            "ablation_dropped_columns": [],
        }

    def load_and_prepare(self) -> Tuple[pd.DataFrame, pd.Series, str, Dict[str, Any]]:
        """CSV'yi yükler, şema/leakage denetimini yapar ve (X, y, target_col, report) döner."""
        df = self._load_csv()
        self._validate_dimensions(df)

        target_col = self._resolve_target_column(df)
        y = self._encode_target(df[target_col], target_col)
        X = df.drop(columns=[target_col]).copy()

        # Eksik değer profilini ham veri üzerinde kaydet (kullanıcının kalite kontrolü için)
        raw_missing_profile = self._audit_missing_values(df)

        # 1. ID sütunları
        X = self._drop_matching_columns(X, self.config.id_columns, "id_columns")
        high_unique_ids = [
            c
            for c in X.select_dtypes(include=["object", "string"]).columns
            if X[c].nunique(dropna=True) == len(X)
        ]
        if high_unique_ids:
            self.dropped_columns["id_columns"].extend(high_unique_ids)
            X = X.drop(columns=high_unique_ids)

        # 2. Redundant geo & sabit sütunlar (örn. Country='United States', State='California', Lat Long)
        X = self._drop_matching_columns(
            X, self.config.redundant_geo_columns, "redundant_geo_columns"
        )
        const_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
        if const_cols:
            self.dropped_columns["constant_columns"] = const_cols
            logger.info("Sabit (tek değerli) sütunlar çıkarıldı: %s", const_cols)
            X = X.drop(columns=const_cols)

        # 3. Bilinen Post-Event Leakage sütunları (Churn Category, Churn Reason, Customer Status vb.)
        known_leak = [
            c
            for c in X.columns
            if c in self.config.known_leakage_columns
            or ("churn" in c.lower() and c != target_col)
        ]
        if known_leak:
            self.dropped_columns["known_leakage_columns"] = known_leak
            logger.warning(
                "POST-EVENT LEAKAGE TEMİZLİĞİ (Bilinen Şema): %s", known_leak
            )
            X = X.drop(columns=known_leak)

        # 4. İstatistiksel Sızıntı Denetimi (Sayısal + Kategorik tekil-özellik ROC-AUC)
        leakage_audit_rows, auto_leak_cols, proxy_warnings = self._statistical_leakage_audit(X, y)
        if auto_leak_cols:
            self.dropped_columns["detected_leakage_columns"] = auto_leak_cols
            logger.warning(
                "POST-EVENT LEAKAGE TEMİZLİĞİ (Tekil AUC >= %.2f): %s",
                self.config.leakage_single_feature_auc,
                auto_leak_cols,
            )
            X = X.drop(columns=auto_leak_cols)

        # 5. Customer Satisfaction (Anket Proxy / MNAR) Özel Denetimi ve Opsiyonel Ablasyon
        satisfaction_audit = self._audit_satisfaction_signal(X, y)
        if self.config.drop_satisfaction:
            sat_to_drop = [c for c in X.columns if c in self.config.satisfaction_columns]
            if sat_to_drop:
                self.dropped_columns["ablation_dropped_columns"] = sat_to_drop
                logger.info(
                    "--drop-satisfaction aktif: %s sütunları ablasyon için çıkarıldı.",
                    sat_to_drop,
                )
                X = X.drop(columns=sat_to_drop)

        # 6. Sonsuz değer temizliği
        num_cols = X.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0 and np.isinf(X[num_cols].to_numpy()).any():
            X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan)

        quality_report = self._build_quality_report(
            raw_df=df,
            X=X,
            y=y,
            target_col=target_col,
            raw_missing_profile=raw_missing_profile,
            leakage_audit_rows=leakage_audit_rows,
            proxy_warnings=proxy_warnings,
            satisfaction_audit=satisfaction_audit,
        )

        logger.info(
            "Veri hazırlığı tamamlandı | Ham: %s -> Modelleme: %s | Churn Oranı: %.2f%%",
            df.shape,
            X.shape,
            quality_report["target_distribution"]["positive_rate_pct"],
        )
        return X, y, target_col, quality_report

    def _load_csv(self) -> pd.DataFrame:
        path = self.config.data_path
        if not path.exists():
            raise FileNotFoundError(
                f"Veri seti bulunamadı: '{path.resolve()}'. "
                "Lütfen --data-path ile doğru dosya yolunu verin."
            )
        try:
            df = pd.read_csv(path)
            logger.info("CSV yüklendi: '%s' | Boyut: %s", path, df.shape)
            return df
        except Exception as exc:
            raise DataValidationError(f"CSV okuma hatası: {exc}") from exc

    def _validate_dimensions(self, df: pd.DataFrame) -> None:
        if df.empty:
            raise DataValidationError("Veri seti boş.")
        if df.shape != (self.config.expected_rows, self.config.expected_cols):
            logger.warning(
                "Boyut uyarısı | Beklenen: (%d, %d) | Gelen: %s",
                self.config.expected_rows,
                self.config.expected_cols,
                df.shape,
            )
        else:
            logger.info("Boyut doğrulandı: %d satır x %d sütun.", *df.shape)

        dup_rows = int(df.duplicated().sum())
        if dup_rows > 0:
            logger.warning("%d adet duplike satır bulundu.", dup_rows)

    def _resolve_target_column(self, df: pd.DataFrame) -> str:
        if self.config.target_col is not None:
            if self.config.target_col not in df.columns:
                raise DataValidationError(
                    f"Hedef sütun '{self.config.target_col}' bulunamadı."
                )
            return self.config.target_col

        for cand in self.config.candidate_target_names:
            if cand in df.columns:
                logger.info("Hedef sütun tespit edildi: '%s'", cand)
                return cand

        raise DataValidationError(
            "Hedef sütun otomatik tespit edilemedi. Lütfen --target-col belirtin."
        )

    @staticmethod
    def _encode_target(series: pd.Series, target_col: str) -> pd.Series:
        if series.isna().any():
            raise DataValidationError(f"Hedef sütun '{target_col}' NaN içeriyor.")
        uniq = set(series.unique())
        if uniq.issubset({0, 1, 0.0, 1.0, False, True}):
            return series.astype(int)
        norm = series.astype(str).str.strip().str.lower()
        mapping = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
        if set(norm.unique()).issubset(mapping.keys()):
            return norm.map(mapping).astype(int)
        raise DataValidationError(f"Hedef sütun ikili (0/1) değil: {uniq}")

    def _drop_matching_columns(
        self, X: pd.DataFrame, candidates: Tuple[str, ...], bucket: str
    ) -> pd.DataFrame:
        found = [c for c in X.columns if c in candidates]
        if found:
            self.dropped_columns[bucket].extend(found)
            logger.info("Sütunlar çıkarıldı (%s): %s", bucket, found)
            return X.drop(columns=found)
        return X

    @staticmethod
    def _audit_missing_values(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Eksik değer taşıyan sütunları yüzdeleriyle raporlar (yapısal NaN denetimi)."""
        missing_info: Dict[str, Dict[str, Any]] = {}
        for col in df.columns:
            n_miss = int(df[col].isna().sum())
            if n_miss > 0:
                missing_info[col] = {
                    "missing_count": n_miss,
                    "missing_pct": round(n_miss / len(df) * 100.0, 2),
                    "dtype": str(df[col].dtype),
                }
        if missing_info:
            logger.warning(
                "Ham veride %d sütunda NaN tespit edildi (Örn. Offer/Customer Satisfaction "
                "yapısal eksiklikleri pipeline içinde özel olarak işlenecektir): %s",
                len(missing_info),
                {k: f"{v['missing_pct']}%" for k, v in missing_info.items()},
            )
        return missing_info

    def _statistical_leakage_audit(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
        """
        Her sütunun tek başına hedefi tahmin etme gücünü (Out-of-Fold / tekil ROC-AUC)
        ölçer. Hem sayısal hem kategorik gizli sızıntıları (örn. Customer Status) yakalar.
        """
        audit_rows: List[Dict[str, Any]] = []
        auto_leak_cols: List[str] = []
        proxy_warnings: List[Dict[str, Any]] = []
        global_rate = float(y.mean())

        for col in X.columns:
            if col in self.config.satisfaction_columns:
                # Customer Satisfaction ayrıntılı olarak _audit_satisfaction_signal'da incelenir
                pass

            try:
                if pd.api.types.is_numeric_dtype(X[col]):
                    valid_mask = X[col].notna()
                    if valid_mask.sum() < 20 or X.loc[valid_mask, col].nunique() < 2:
                        continue
                    raw_auc = float(roc_auc_score(y[valid_mask], X.loc[valid_mask, col]))
                    sym_auc = max(raw_auc, 1.0 - raw_auc)
                else:
                    # Kategorik sütun: 5-fold OOF hedef ortalaması ile overfitting'siz tekil AUC
                    s = X[col].fillna("__MISSING__").astype(str)
                    if s.nunique() < 2:
                        continue
                    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.config.random_state)
                    oof_score = np.zeros(len(s), dtype=float)
                    for tr_idx, va_idx in skf.split(X, y):
                        stats = y.iloc[tr_idx].groupby(s.iloc[tr_idx]).agg(["mean", "count"])
                        smooth = (stats["mean"] * stats["count"] + global_rate * 10.0) / (
                            stats["count"] + 10.0
                        )
                        oof_score[va_idx] = s.iloc[va_idx].map(smooth).fillna(global_rate).to_numpy()
                    raw_auc = float(roc_auc_score(y, oof_score))
                    sym_auc = max(raw_auc, 1.0 - raw_auc)

                row = {
                    "feature": col,
                    "dtype": str(X[col].dtype),
                    "single_feature_auc": round(sym_auc, 4),
                    "missing_pct": round(float(X[col].isna().mean() * 100.0), 2),
                }
                audit_rows.append(row)

                if sym_auc >= self.config.leakage_single_feature_auc:
                    auto_leak_cols.append(col)
                elif sym_auc >= self.config.proxy_warning_auc:
                    proxy_warnings.append(row)
                    logger.warning(
                        "YÜKSEK SİNYAL / PROXY UYARISI: '%s' tek başına %.4f ROC-AUC veriyor! "
                        "Üretim anında (churn öncesi) mevcut olduğundan emin olun.",
                        col,
                        sym_auc,
                    )
            except Exception:
                continue

        audit_rows.sort(key=lambda r: r["single_feature_auc"], reverse=True)
        return audit_rows, auto_leak_cols, proxy_warnings

    def _audit_satisfaction_signal(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Customer Satisfaction sütununun MNAR dağılımını ve churn oranlarını denetler."""
        sat_col = next((c for c in self.config.satisfaction_columns if c in X.columns), None)
        if sat_col is None:
            return {"present": False}

        is_missing = X[sat_col].isna()
        churn_when_missing = float(y[is_missing].mean()) if is_missing.any() else None
        churn_when_present = float(y[~is_missing].mean()) if (~is_missing).any() else None

        by_score = (
            pd.DataFrame({"score": X[sat_col], "y": y})
            .dropna()
            .groupby("score")["y"]
            .agg(["count", "mean"])
            .to_dict(orient="index")
        )
        formatted_by_score = {
            str(k): {"count": int(v["count"]), "churn_rate": round(float(v["mean"]), 4)}
            for k, v in by_score.items()
        }

        logger.info(
            "Anket Denetimi ('%s') | Eksik Oranı: %.1f%% | Eksikken Churn: %s | Doluyken Churn: %s",
            sat_col,
            float(is_missing.mean() * 100.0),
            f"{churn_when_missing:.2%}" if churn_when_missing is not None else "N/A",
            f"{churn_when_present:.2%}" if churn_when_present is not None else "N/A",
        )
        return {
            "present": True,
            "column": sat_col,
            "missing_pct": round(float(is_missing.mean() * 100.0), 2),
            "churn_rate_when_missing": round(churn_when_missing, 4)
            if churn_when_missing is not None
            else None,
            "churn_rate_when_present": round(churn_when_present, 4)
            if churn_when_present is not None
            else None,
            "churn_rate_by_score": formatted_by_score,
            "ablation_note": (
                "Eger anket yalnizca churn sonrasi veya belirli segmentlerden toplaniyorsa "
                "--drop-satisfaction ile ablasyon testi yapin."
            ),
        }

    def _build_quality_report(
        self,
        raw_df: pd.DataFrame,
        X: pd.DataFrame,
        y: pd.Series,
        target_col: str,
        raw_missing_profile: Dict[str, Dict[str, Any]],
        leakage_audit_rows: List[Dict[str, Any]],
        proxy_warnings: List[Dict[str, Any]],
        satisfaction_audit: Dict[str, Any],
    ) -> Dict[str, Any]:
        pos_count = int((y == 1).sum())
        neg_count = int((y == 0).sum())

        return {
            "raw_shape": {"rows": int(raw_df.shape[0]), "cols": int(raw_df.shape[1])},
            "modeling_input_shape": {"rows": int(X.shape[0]), "cols": int(X.shape[1])},
            "duplicate_rows_raw": int(raw_df.duplicated().sum()),
            "target_column": target_col,
            "target_distribution": {
                "stayed_0": neg_count,
                "churned_1": pos_count,
                "positive_rate_pct": round(pos_count / len(y) * 100.0, 2),
                "imbalance_ratio": round(neg_count / max(pos_count, 1), 3),
            },
            "raw_missing_values": raw_missing_profile,
            "dropped_columns": self.dropped_columns,
            "satisfaction_signal_audit": satisfaction_audit,
            "high_signal_proxy_warnings": proxy_warnings,
            "top_15_single_feature_auc": leakage_audit_rows[:15],
        }


# =============================================================================
# 5. MODEL HAVUZU VE EĞİTİM ORKESTRASYONU
# =============================================================================


def build_candidate_pipelines(
    y_train: pd.Series, config: PipelineConfig
) -> Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]]:
    """
    Her aday modeli kendi sızıntısız [DomainFE -> DynamicPreprocessor -> Classifier]
    pipeline'ı ve hiperparametre arama uzayıyla oluşturur.
    """
    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = round(neg_count / pos_count, 3)

    def _make_pipe(classifier: BaseEstimator, scale_continuous: bool) -> Pipeline:
        return Pipeline(
            steps=[
                (
                    "domain_fe",
                    TelcoDomainFeatureEngineer(
                        force_categorical_columns=config.force_categorical_columns
                    ),
                ),
                (
                    "preprocessor",
                    DynamicTelcoPreprocessor(
                        scale_continuous=scale_continuous,
                        high_cardinality_threshold=config.high_cardinality_threshold,
                        random_state=config.random_state,
                    ),
                ),
                ("classifier", classifier),
            ]
        )

    candidates: Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]] = {}

    # 1. Logistic Regression (Yüksek yorumlanabilirlik, güçlü lineer baseline)
    candidates["LogisticRegression"] = (
        _make_pipe(
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=config.random_state,
            ),
            scale_continuous=True,
        ),
        {
            "classifier__C": [0.005, 0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0],
            "classifier__class_weight": ["balanced", None],
        },
    )

    # 2. Random Forest
    candidates["RandomForest"] = (
        _make_pipe(
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=config.random_state,
                n_jobs=-1,
            ),
            scale_continuous=False,
        ),
        {
            "classifier__n_estimators": [200, 350, 500],
            "classifier__max_depth": [6, 10, 14, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 3, 6, 10],
            "classifier__max_features": ["sqrt", "log2", 0.5],
            "classifier__class_weight": ["balanced_subsample", "balanced", None],
        },
    )

    # 3. HistGradientBoostingClassifier
    hgb_kwargs: Dict[str, Any] = {
        "random_state": config.random_state,
        "early_stopping": True,
    }
    if _supports_param(HistGradientBoostingClassifier, "class_weight"):
        hgb_kwargs["class_weight"] = "balanced"

    hgb_params: Dict[str, List[Any]] = {
        "classifier__learning_rate": [0.02, 0.05, 0.1],
        "classifier__max_iter": [150, 250, 400],
        "classifier__max_leaf_nodes": [15, 31, 63],
        "classifier__min_samples_leaf": [15, 30, 50],
        "classifier__l2_regularization": [0.0, 0.5, 2.0, 5.0],
    }
    if _supports_param(HistGradientBoostingClassifier, "class_weight"):
        hgb_params["classifier__class_weight"] = ["balanced", None]

    candidates["HistGradientBoosting"] = (
        _make_pipe(HistGradientBoostingClassifier(**hgb_kwargs), scale_continuous=False),
        hgb_params,
    )

    # 4. Opsiyonel: XGBoost
    if HAS_XGBOOST:
        candidates["XGBoost"] = (
            _make_pipe(
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=4,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=config.random_state,
                    n_jobs=-1,
                ),
                scale_continuous=False,
            ),
            {
                "classifier__n_estimators": [200, 350, 500],
                "classifier__max_depth": [3, 4, 5],
                "classifier__learning_rate": [0.02, 0.05, 0.08],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__reg_lambda": [1.0, 5.0, 10.0],
                "classifier__scale_pos_weight": [1.0, scale_pos_weight],
            },
        )

    # 5. Opsiyonel: LightGBM
    if HAS_LIGHTGBM:
        candidates["LightGBM"] = (
            _make_pipe(
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    class_weight="balanced",
                    random_state=config.random_state,
                    verbose=-1,
                    n_jobs=-1,
                ),
                scale_continuous=False,
            ),
            {
                "classifier__n_estimators": [200, 350, 500],
                "classifier__num_leaves": [15, 31, 63],
                "classifier__learning_rate": [0.02, 0.05, 0.08],
                "classifier__min_child_samples": [20, 40, 60],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__class_weight": ["balanced", None],
            },
        )

    return candidates


class ModelTrainer:
    """Stratified K-Fold benchmark, Top-K optimizasyon ve OOF Brier bazlı kalibrasyon."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cv = StratifiedKFold(
            n_splits=config.cv_folds,
            shuffle=True,
            random_state=config.random_state,
        )

    def benchmark_models(
        self,
        candidates: Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]],
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Tuple[pd.DataFrame, List[str]]:
        scoring = {
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
            "f1": "f1",
            "recall": "recall",
            "precision": "precision",
        }
        records: List[Dict[str, Any]] = []
        logger.info(
            "%d aday model %d-Fold Stratified CV ile kıyaslanıyor (TargetEncoder=%s)...",
            len(candidates),
            self.config.cv_folds,
            HAS_SKLEARN_TARGET_ENCODER,
        )

        for name, (pipe, _) in candidates.items():
            cv_res = cross_validate(
                estimator=pipe,
                X=X_train,
                y=y_train,
                cv=self.cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=True,
            )
            train_auc = float(np.mean(cv_res["train_roc_auc"]))
            val_auc = float(np.mean(cv_res["test_roc_auc"]))
            rec = {
                "model": name,
                "cv_roc_auc_mean": round(val_auc, 4),
                "cv_roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 4),
                "cv_pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_recall_mean": round(float(np.mean(cv_res["test_recall"])), 4),
                "cv_precision_mean": round(float(np.mean(cv_res["test_precision"])), 4),
                "train_roc_auc_mean": round(train_auc, 4),
                "overfit_gap_auc": round(train_auc - val_auc, 4),
            }
            records.append(rec)
            logger.info(
                "%-22s | ROC-AUC: %.4f (±%.4f) | PR-AUC: %.4f | F1: %.4f | Overfit Gap: %.4f",
                name,
                rec["cv_roc_auc_mean"],
                rec["cv_roc_auc_std"],
                rec["cv_pr_auc_mean"],
                rec["cv_f1_mean"],
                rec["overfit_gap_auc"],
            )

        results_df = (
            pd.DataFrame(records)
            .sort_values(by=f"cv_{self.config.primary_metric}_mean", ascending=False)
            .reset_index(drop=True)
        )
        return results_df, results_df["model"].tolist()

    def tune_top_models(
        self,
        ranked_models: List[str],
        candidates: Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]],
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Tuple[str, BaseEstimator, Dict[str, Any], float, List[Dict[str, Any]]]:
        top_k = ranked_models[: max(1, min(self.config.tune_top_k, len(ranked_models)))]
        logger.info("Top-%d model hiperparametre optimizasyonuna alınıyor: %s", len(top_k), top_k)

        summary: List[Dict[str, Any]] = []
        best_name = ""
        best_est: Optional[BaseEstimator] = None
        best_params: Dict[str, Any] = {}
        best_score = -1.0

        for name in top_k:
            pipe, param_grid = candidates[name]
            total_combos = int(np.prod([len(v) for v in param_grid.values()]))
            n_iter = min(self.config.n_iter_search, total_combos)

            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_grid,
                n_iter=n_iter,
                scoring=self.config.primary_metric,
                cv=self.cv,
                random_state=self.config.random_state,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            score = float(search.best_score_)
            summary.append(
                {
                    "model": name,
                    f"tuned_cv_{self.config.primary_metric}": round(score, 4),
                    "best_params": search.best_params_,
                }
            )
            logger.info(
                "Tuning | %-22s | CV %s: %.4f | Params: %s",
                name,
                self.config.primary_metric,
                score,
                search.best_params_,
            )

            if score > best_score:
                best_score = score
                best_name = name
                best_est = search.best_estimator_
                best_params = search.best_params_

        assert best_est is not None
        logger.info("ŞAMPİYON MODEL: %s (CV %s = %.4f)", best_name, self.config.primary_metric, best_score)
        return best_name, best_est, best_params, best_score, summary

    def maybe_calibrate_model(
        self,
        model: BaseEstimator,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Tuple[BaseEstimator, Dict[str, Any]]:
        raw_oof = cross_val_predict(
            clone(model),
            X_train,
            y_train,
            cv=self.cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        raw_brier = float(brier_score_loss(y_train, raw_oof))
        raw_auc = float(roc_auc_score(y_train, raw_oof))

        if not self.config.enable_calibration:
            return model, {
                "applied": False,
                "reason": "disabled_by_config",
                "raw_oof_brier": round(raw_brier, 4),
                "raw_oof_auc": round(raw_auc, 4),
            }

        cal_kwargs: Dict[str, Any] = {"method": "sigmoid", "cv": 3}
        if _supports_param(CalibratedClassifierCV, "estimator"):
            cal_kwargs["estimator"] = clone(model)
        else:
            cal_kwargs["base_estimator"] = clone(model)

        cal_model = CalibratedClassifierCV(**cal_kwargs)
        cal_oof = cross_val_predict(
            clone(cal_model),
            X_train,
            y_train,
            cv=self.cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        cal_brier = float(brier_score_loss(y_train, cal_oof))
        cal_auc = float(roc_auc_score(y_train, cal_oof))

        if (cal_brier < raw_brier - 0.002) and (cal_auc >= raw_auc - 0.002):
            cal_model.fit(X_train, y_train)
            logger.info(
                "Sigmoid Kalibrasyon UYGULANDI | OOF Brier: %.4f -> %.4f | OOF AUC: %.4f -> %.4f",
                raw_brier,
                cal_brier,
                raw_auc,
                cal_auc,
            )
            return cal_model, {
                "applied": True,
                "method": "sigmoid",
                "raw_oof_brier": round(raw_brier, 4),
                "calibrated_oof_brier": round(cal_brier, 4),
                "raw_oof_auc": round(raw_auc, 4),
                "calibrated_oof_auc": round(cal_auc, 4),
            }

        logger.info(
            "Kalibrasyon atlandı (ham model yeterince kalibreli) | Raw Brier: %.4f vs Cal: %.4f",
            raw_brier,
            cal_brier,
        )
        return model, {
            "applied": False,
            "reason": "no_significant_brier_gain",
            "raw_oof_brier": round(raw_brier, 4),
            "calibrated_oof_brier": round(cal_brier, 4),
            "raw_oof_auc": round(raw_auc, 4),
            "calibrated_oof_auc": round(cal_auc, 4),
        }


# =============================================================================
# 6. DEĞERLENDİRME, CLTV-AĞIRLIKLI ROI OPTİMİZASYONU VE TEŞHİS PANOSU
# =============================================================================


class ModelEvaluator:
    """Teknik metrikler, KS/Lift, CLTV tabanlı beklenen net kâr ve 6 panelli teşhis üretir."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cv = StratifiedKFold(
            n_splits=config.cv_folds,
            shuffle=True,
            random_state=config.random_state,
        )

    @staticmethod
    def compute_ks_and_lift(y_true: pd.Series, y_prob: np.ndarray) -> Dict[str, float]:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ks_stat = float(np.max(tpr - fpr))

        eval_df = pd.DataFrame({"y": y_true.to_numpy(), "p": y_prob}).sort_values(
            by="p", ascending=False
        )
        base_rate = float(eval_df["y"].mean())

        def _lift_at(frac: float) -> Tuple[float, float]:
            top_n = max(1, int(len(eval_df) * frac))
            top_slice = eval_df.iloc[:top_n]
            capture = float(top_slice["y"].sum() / max(eval_df["y"].sum(), 1))
            lift = float(top_slice["y"].mean() / max(base_rate, 1e-9))
            return round(lift, 3), round(capture * 100.0, 2)

        lift_10, cap_10 = _lift_at(0.10)
        lift_20, cap_20 = _lift_at(0.20)
        return {
            "ks_statistic": round(ks_stat, 4),
            "lift_top_10pct": lift_10,
            "churn_captured_top_10pct_rate": cap_10,
            "lift_top_20pct": lift_20,
            "churn_captured_top_20pct_rate": cap_20,
        }

    def _compute_cltv_net_value(
        self, y_true: np.ndarray, y_pred: np.ndarray, cltv_values: Optional[np.ndarray]
    ) -> Optional[float]:
        """
        CLTV tabanlı beklenen net elde tutma kârını ($) hesaplar:
            - Her hedeflenen gerçek churn (TP) için: CLTV * realization_factor * save_rate - offer_cost
            - Her hedeflenen yanlış alarm (FP) için: -offer_cost
        """
        if cltv_values is None:
            return None
        targeted = y_pred == 1
        saved_value = (
            cltv_values
            * self.config.cltv_realization_factor
            * self.config.retention_save_rate
            * ((y_true == 1) & targeted)
        )
        campaign_cost = self.config.retention_offer_cost * targeted
        return float(np.sum(saved_value - campaign_cost))

    def optimize_thresholds_oof(
        self, model: BaseEstimator, X_train: pd.DataFrame, y_train: pd.Series
    ) -> Tuple[Dict[str, float], pd.DataFrame]:
        """
        Yalnızca eğitim setinin OOF tahminleriyle 3 karar eşiğini optimize eder:
            1. F1-Optimal
            2. FN/FP Sabit Maliyet Optimal
            3. CLTV Net Elde Tutma Kârı Optimal (CLTV sütunu mevcutsa)
        """
        oof_probs = cross_val_predict(
            clone(model),
            X_train,
            y_train,
            cv=self.cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

        thresholds = np.linspace(0.10, 0.90, 161)
        y_arr = y_train.to_numpy()
        cltv_arr = (
            pd.to_numeric(X_train["CLTV"], errors="coerce").fillna(X_train["CLTV"].median()).to_numpy()
            if "CLTV" in X_train.columns
            else None
        )

        rows: List[Dict[str, float]] = []
        best_f1_t, best_f1 = 0.50, -1.0
        best_cost_t, min_cost = 0.50, float("inf")
        best_cltv_t, max_cltv_profit = 0.50, float("-inf")

        for t in thresholds:
            preds = (oof_probs >= t).astype(int)
            prec = float(precision_score(y_arr, preds, zero_division=0))
            rec = float(recall_score(y_arr, preds, zero_division=0))
            f1 = float(f1_score(y_arr, preds, zero_division=0))
            tn, fp, fn, tp = confusion_matrix(y_arr, preds).ravel()
            cost = float(fn * self.config.fn_cost + fp * self.config.fp_cost)
            cltv_net = self._compute_cltv_net_value(y_arr, preds, cltv_arr)

            rows.append(
                {
                    "threshold": float(t),
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "business_cost": cost,
                    "cltv_net_value": cltv_net if cltv_net is not None else 0.0,
                }
            )
            if f1 > best_f1:
                best_f1, best_f1_t = f1, float(t)
            if cost < min_cost:
                min_cost, best_cost_t = cost, float(t)
            if cltv_net is not None and cltv_net > max_cltv_profit:
                max_cltv_profit, best_cltv_t = cltv_net, float(t)

        result_thresholds: Dict[str, float] = {
            "default_threshold": 0.50,
            "f1_optimal_threshold": round(best_f1_t, 4),
            "business_cost_threshold": round(best_cost_t, 4),
        }
        if cltv_arr is not None:
            result_thresholds["cltv_roi_optimal_threshold"] = round(best_cltv_t, 4)

        logger.info(
            "OOF Eşik Optimizasyonu | F1-Opt: %.3f | Maliyet-Opt: %.3f | CLTV-ROI-Opt: %s",
            best_f1_t,
            best_cost_t,
            f"{best_cltv_t:.3f} (OOF Net=${max_cltv_profit:,.0f})" if cltv_arr is not None else "N/A",
        )
        return result_thresholds, pd.DataFrame(rows)

    def evaluate_on_test(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        thresholds: Dict[str, float],
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        brier = float(brier_score_loss(y_test, y_prob))
        business_disc = self.compute_ks_and_lift(y_test, y_prob)

        y_arr = y_test.to_numpy()
        cltv_arr = (
            pd.to_numeric(X_test["CLTV"], errors="coerce").fillna(X_test["CLTV"].median()).to_numpy()
            if "CLTV" in X_test.columns
            else None
        )

        thresh_reports: Dict[str, Dict[str, Any]] = {}
        for label, thresh in thresholds.items():
            y_pred = (y_prob >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_arr, y_pred).ravel()
            cost = float(fn * self.config.fn_cost + fp * self.config.fp_cost)
            cltv_net = self._compute_cltv_net_value(y_arr, y_pred, cltv_arr)

            thresh_reports[label] = {
                "threshold": thresh,
                "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                "business_cost": round(cost, 2),
                "expected_cltv_net_value_usd": round(cltv_net, 2) if cltv_net is not None else None,
            }

        opt_t = thresholds["f1_optimal_threshold"]
        logger.info("=" * 78)
        logger.info("HOLD-OUT TEST SETİ DEĞERLENDİRME ÖZETİ")
        logger.info(
            "ROC-AUC: %.4f | PR-AUC: %.4f | Brier: %.4f | KS-Stat: %.4f",
            roc_auc,
            pr_auc,
            brier,
            business_disc["ks_statistic"],
        )
        logger.info(
            "Hedefleme Kazancı | Lift@10%%: %.2fx (Churn'ün %%%.1f'i) | Lift@20%%: %.2fx (Churn'ün %%%.1f'i)",
            business_disc["lift_top_10pct"],
            business_disc["churn_captured_top_10pct_rate"],
            business_disc["lift_top_20pct"],
            business_disc["churn_captured_top_20pct_rate"],
        )
        logger.info("-" * 78)
        for label, m in thresh_reports.items():
            cltv_str = (
                f" | CLTV Net: ${m['expected_cltv_net_value_usd']:,.0f}"
                if m["expected_cltv_net_value_usd"] is not None
                else ""
            )
            logger.info(
                "%-28s (t=%.3f) | P: %.4f | R: %.4f | F1: %.4f | Maliyet: %.1f%s",
                label,
                m["threshold"],
                m["precision"],
                m["recall"],
                m["f1_score"],
                m["business_cost"],
                cltv_str,
            )
        logger.info("-" * 78)
        logger.info(
            "Sınıflandırma Raporu (F1-Optimal Eşik = %.3f):\n%s",
            opt_t,
            classification_report(
                y_test, (y_prob >= opt_t).astype(int), target_names=["Kalıcı (0)", "Churn (1)"]
            ),
        )
        logger.info("=" * 78)

        return (
            {
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "brier_score": round(brier, 4),
                "business_discrimination": business_disc,
                "threshold_evaluations": thresh_reports,
            },
            y_prob,
        )

    def compute_feature_importance(
        self,
        model: BaseEstimator,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        top_n: int = 15,
    ) -> pd.DataFrame:
        """Ham iş özellikleri bazında model-bağımsız Permutation Feature Importance hesaplar."""
        logger.info("Permutation Feature Importance hesaplanıyor (ROC-AUC bazlı)...")
        perm = permutation_importance(
            estimator=model,
            X=X_test,
            y=y_test,
            scoring="roc_auc",
            n_repeats=10,
            random_state=self.config.random_state,
            n_jobs=-1,
        )
        imp_df = (
            pd.DataFrame(
                {
                    "feature": X_test.columns,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values(by="importance_mean", ascending=False)
            .reset_index(drop=True)
        )
        logger.info("En etkili ilk 5 özellik:\n%s", imp_df.head(5).to_string(index=False))
        return imp_df.head(top_n)

    def save_diagnostic_plots(
        self,
        y_test: pd.Series,
        y_prob: np.ndarray,
        thresholds: Dict[str, float],
        oof_curve_df: pd.DataFrame,
        feature_imp_df: pd.DataFrame,
        model_name: str,
        output_path: Path,
    ) -> None:
        """2x3 teşhis panosu üretir ve diske kaydeder."""
        fig, axes = plt.subplots(2, 3, figsize=(19, 11))
        fig.suptitle(
            f"Telco Churn Model Kalite & İş Teşhis Panosu — {model_name}",
            fontsize=16,
            fontweight="bold",
            y=0.98,
        )

        # 1. ROC Eğrisi
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        axes[0, 0].plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"AUC = {roc_auc:.4f}")
        axes[0, 0].plot([0, 1], [0, 1], color="#94a3b8", lw=1.4, linestyle="--", label="Rastgele")
        axes[0, 0].set_title("1. ROC Eğrisi", fontweight="bold")
        axes[0, 0].set_xlabel("False Positive Rate")
        axes[0, 0].set_ylabel("True Positive Rate")
        axes[0, 0].legend(loc="lower right")
        axes[0, 0].grid(alpha=0.25)

        # 2. Precision-Recall Eğrisi
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        base_rate = float(y_test.mean())
        axes[0, 1].plot(rec, prec, color="#059669", lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
        axes[0, 1].axhline(
            base_rate, color="#94a3b8", lw=1.4, linestyle="--", label=f"Base ({base_rate:.2f})"
        )
        axes[0, 1].set_title("2. Precision-Recall Eğrisi", fontweight="bold")
        axes[0, 1].set_xlabel("Recall")
        axes[0, 1].set_ylabel("Precision")
        axes[0, 1].legend(loc="upper right")
        axes[0, 1].grid(alpha=0.25)

        # 3. Kalibrasyon Eğrisi
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, y_prob)
        axes[0, 2].plot(
            prob_pred, prob_true, "s-", color="#7c3aed", lw=2.0, label=f"Model (Brier={brier:.4f})"
        )
        axes[0, 2].plot([0, 1], [0, 1], color="#94a3b8", lw=1.4, linestyle="--", label="İdeal")
        axes[0, 2].set_title("3. Olasılık Kalibrasyonu", fontweight="bold")
        axes[0, 2].set_xlabel("Tahmin Edilen Ortalama Olasılık")
        axes[0, 2].set_ylabel("Gerçekleşen Churn Oranı")
        axes[0, 2].legend(loc="upper left")
        axes[0, 2].grid(alpha=0.25)

        # 4. Eşik Optimizasyonu (Precision / Recall / F1)
        axes[1, 0].plot(oof_curve_df["threshold"], oof_curve_df["precision"], label="Precision", color="#0284c7", lw=1.8)
        axes[1, 0].plot(oof_curve_df["threshold"], oof_curve_df["recall"], label="Recall", color="#dc2626", lw=1.8)
        axes[1, 0].plot(oof_curve_df["threshold"], oof_curve_df["f1"], label="F1 Score", color="#16a34a", lw=2.2)
        axes[1, 0].axvline(
            thresholds["f1_optimal_threshold"],
            color="#16a34a",
            linestyle="--",
            label=f"F1 Opt ({thresholds['f1_optimal_threshold']:.2f})",
        )
        if "cltv_roi_optimal_threshold" in thresholds:
            axes[1, 0].axvline(
                thresholds["cltv_roi_optimal_threshold"],
                color="#ea580c",
                linestyle=":",
                lw=2.2,
                label=f"CLTV ROI Opt ({thresholds['cltv_roi_optimal_threshold']:.2f})",
            )
        axes[1, 0].set_title("4. Eşik Optimizasyonu (OOF)", fontweight="bold")
        axes[1, 0].set_xlabel("Karar Eşiği (Threshold)")
        axes[1, 0].set_ylabel("Skor")
        axes[1, 0].legend(loc="best", fontsize=8.5)
        axes[1, 0].grid(alpha=0.25)

        # 5. Confusion Matrix (F1-Optimal Eşik)
        opt_t = thresholds["f1_optimal_threshold"]
        cm = confusion_matrix(y_test, (y_prob >= opt_t).astype(int))
        im = axes[1, 1].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
        axes[1, 1].set_xticks([0, 1])
        axes[1, 1].set_yticks([0, 1])
        axes[1, 1].set_xticklabels(["Kalıcı (0)", "Churn (1)"])
        axes[1, 1].set_yticklabels(["Kalıcı (0)", "Churn (1)"])
        axes[1, 1].set_title(f"5. Confusion Matrix (t={opt_t:.3f})", fontweight="bold")
        axes[1, 1].set_xlabel("Tahmin Edilen")
        axes[1, 1].set_ylabel("Gerçek")

        mid = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / cm.sum() * 100.0
                axes[1, 1].text(
                    j,
                    i,
                    f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > mid else "black",
                    fontsize=11,
                    fontweight="bold",
                )

        # 6. Top-15 Permutation Feature Importance
        plot_df = feature_imp_df.iloc[::-1]
        axes[1, 2].barh(
            plot_df["feature"],
            plot_df["importance_mean"],
            xerr=plot_df["importance_std"],
            color="#4f46e5",
            alpha=0.88,
            ecolor="#94a3b8",
            capsize=3,
        )
        axes[1, 2].set_title("6. En Önemli 15 Özellik (Permutation AUC)", fontweight="bold")
        axes[1, 2].set_xlabel("Ortalama ROC-AUC Düşüşü")
        axes[1, 2].grid(axis="x", alpha=0.25)

        plt.tight_layout(rect=[0, 0.02, 1, 0.95])
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        logger.info("Teşhis panosu kaydedildi: %s", output_path)


# =============================================================================
# 7. ÜRETİM ORTAMI TAHMİNLEME KATMANI (CLTV-AWARE INFERENCE)
# =============================================================================


class ChurnPredictor:
    """Eğitilmiş pipeline'ı yükleyerek müşteri bazlı risk + CLTV öncelik skoru üretir."""

    def __init__(self, model: BaseEstimator, metadata: Dict[str, Any]) -> None:
        self.model = model
        self.metadata = metadata
        self.expected_features: List[str] = metadata["feature_columns"]
        self.default_threshold: float = metadata["thresholds"]["f1_optimal_threshold"]

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path) -> "ChurnPredictor":
        model_path = artifacts_dir / "telco_churn_model.joblib"
        meta_path = artifacts_dir / "model_metadata.json"
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Model artefaktları bulunamadı: '{artifacts_dir.resolve()}'."
            )
        model = joblib.load(model_path)
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
        return cls(model=model, metadata=metadata)

    def predict_risk(
        self, df: pd.DataFrame, threshold: Optional[float] = None
    ) -> pd.DataFrame:
        missing_cols = set(self.expected_features) - set(df.columns)
        if missing_cols:
            raise DataValidationError(
                f"Tahmin verisinde eksik sütunlar var: {sorted(missing_cols)}"
            )

        active_t = threshold if threshold is not None else self.default_threshold
        X_infer = df[self.expected_features].copy()

        probs = self.model.predict_proba(X_infer)[:, 1]
        preds = (probs >= active_t).astype(int)

        high_cut = max(active_t + 0.15, 0.70)
        risk_segment = np.where(
            probs >= high_cut,
            "HIGH_RISK",
            np.where(probs >= active_t, "MEDIUM_RISK", "LOW_RISK"),
        )

        # CLTV mevcutsa "Risk x CLTV" tabanlı beklenen kayıp ($) hesapla (kampanya önceliği)
        if "CLTV" in X_infer.columns:
            cltv = pd.to_numeric(X_infer["CLTV"], errors="coerce").fillna(0.0).to_numpy()
            expected_cltv_at_risk = np.round(probs * cltv, 2)
        else:
            expected_cltv_at_risk = np.full(len(df), np.nan)

        action = np.where(
            risk_segment == "HIGH_RISK",
            "Acil VIP Elde Tutma Aramasi + Kontrat Indirimi",
            np.where(
                risk_segment == "MEDIUM_RISK",
                "Proaktif Sadakat / Paket Yukseltme Teklifi",
                "Standart Iletisim",
            ),
        )

        return pd.DataFrame(
            {
                "churn_probability": np.round(probs, 4),
                "churn_prediction": preds,
                "risk_segment": risk_segment,
                "expected_cltv_at_risk_usd": expected_cltv_at_risk,
                "recommended_action": action,
            },
            index=df.index,
        )


# =============================================================================
# 8. ARTEFAKT KAYDI, ORKESTRASYON VE CLI
# =============================================================================


def save_artifacts(
    config: PipelineConfig,
    final_model: BaseEstimator,
    best_model_name: str,
    best_params: Dict[str, Any],
    best_cv_score: float,
    tuning_summary: List[Dict[str, Any]],
    calibration_info: Dict[str, Any],
    benchmark_df: pd.DataFrame,
    thresholds: Dict[str, float],
    eval_summary: Dict[str, Any],
    feature_imp_df: pd.DataFrame,
    quality_report: Dict[str, Any],
    feature_columns: List[str],
    target_col: str,
) -> None:
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_model, config.artifacts_dir / "telco_churn_model.joblib")
    benchmark_df.to_csv(config.artifacts_dir / "cv_benchmark_results.csv", index=False)
    feature_imp_df.to_csv(config.artifacts_dir / "feature_importance.csv", index=False)

    with (config.artifacts_dir / "data_quality_report.json").open("w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2, ensure_ascii=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(config.data_path),
        "target_column": target_col,
        "n_raw_features_used": len(feature_columns),
        "feature_columns": feature_columns,
        "selected_model": best_model_name,
        "best_cv_score": round(best_cv_score, 4),
        "best_hyperparameters": best_params,
        "top_k_tuning_summary": tuning_summary,
        "calibration": calibration_info,
        "thresholds": thresholds,
        "test_evaluation": eval_summary,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
    }

    with (config.artifacts_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info("Tüm artefaktlar '%s' dizinine kaydedildi.", config.artifacts_dir.resolve())


def run_pipeline(config: PipelineConfig) -> None:
    logger.info("Telco Churn (46-Col Extended Schema) ML Pipeline başlatılıyor...")
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Veri yükleme, yapısal eksik denetimi ve Post-Event Leakage temizliği
    data_manager = TelcoDataManager(config)
    X, y, target_col, quality_report = data_manager.load_and_prepare()

    # 2. Stratified Train / Test bölünmesi (tüm istatistiksel öğrenmeden önce)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )
    logger.info("Veri bölündü | Train: %s | Test: %s", X_train.shape, X_test.shape)

    # 3. Çoklu model Stratified K-Fold CV benchmark (DomainFE + DynamicPreprocessor dahil)
    candidates = build_candidate_pipelines(y_train, config)
    trainer = ModelTrainer(config)
    benchmark_df, ranked_models = trainer.benchmark_models(candidates, X_train, y_train)

    # 4. Top-K modellerin hiperparametre optimizasyonu
    (
        best_model_name,
        tuned_model,
        best_params,
        best_cv_score,
        tuning_summary,
    ) = trainer.tune_top_models(ranked_models, candidates, X_train, y_train)

    # 5. Akıllı Olasılık Kalibrasyonu (OOF Brier kontrollü)
    final_model, calibration_info = trainer.maybe_calibrate_model(tuned_model, X_train, y_train)

    # 6. OOF eşik optimizasyonu (F1, FN/FP Maliyet, CLTV Net ROI) & Hold-out Test değerlendirmesi
    evaluator = ModelEvaluator(config)
    thresholds, oof_curve_df = evaluator.optimize_thresholds_oof(final_model, X_train, y_train)
    eval_summary, y_test_prob = evaluator.evaluate_on_test(
        model=final_model,
        X_test=X_test,
        y_test=y_test,
        thresholds=thresholds,
    )

    # 7. Permutation Feature Importance & 2x3 teşhis grafikleri
    feature_imp_df = evaluator.compute_feature_importance(final_model, X_test, y_test, top_n=15)
    evaluator.save_diagnostic_plots(
        y_test=y_test,
        y_prob=y_test_prob,
        thresholds=thresholds,
        oof_curve_df=oof_curve_df,
        feature_imp_df=feature_imp_df,
        model_name=f"{best_model_name} ({'Calibrated' if calibration_info['applied'] else 'Raw'})",
        output_path=config.artifacts_dir / "model_diagnostics.png",
    )

    # 8. Artefakt kaydı
    save_artifacts(
        config=config,
        final_model=final_model,
        best_model_name=best_model_name,
        best_params=best_params,
        best_cv_score=best_cv_score,
        tuning_summary=tuning_summary,
        calibration_info=calibration_info,
        benchmark_df=benchmark_df,
        thresholds=thresholds,
        eval_summary=eval_summary,
        feature_imp_df=feature_imp_df,
        quality_report=quality_report,
        feature_columns=X_train.columns.tolist(),
        target_col=target_col,
    )

    # 9. Inference Smoke Test (CLTV Risk Önceliklendirmeli)
    predictor = ChurnPredictor.from_artifacts(config.artifacts_dir)
    sample_preds = predictor.predict_risk(X_test.head(5))
    logger.info("Inference Smoke Test (İlk 5 Test Müşterisi):\n%s", sample_preds.to_string())
    logger.info("Pipeline başarıyla tamamlandı.")


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(
        description="Telco Customer Churn (46-Col Extended) — Production ML & Leakage Audit Pipeline"
    )
    parser.add_argument("--data-path", type=Path, default=Path("telco_churn_data.csv"))
    parser.add_argument("--target-col", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--tune-top-k", type=int, default=2)
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--fn-cost", type=float, default=5.0)
    parser.add_argument("--fp-cost", type=float, default=1.0)
    parser.add_argument("--retention-cost", type=float, default=150.0)
    parser.add_argument("--save-rate", type=float, default=0.30)
    parser.add_argument(
        "--drop-satisfaction",
        action="store_true",
        help="Customer Satisfaction sütununu çıkararak anket-bağımsız ablasyon testi yapar",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Olasılık kalibrasyonu kontrolünü devre dışı bırakır",
    )

    args = parser.parse_args()
    return PipelineConfig(
        data_path=args.data_path,
        target_col=args.target_col,
        artifacts_dir=args.artifacts_dir,
        tune_top_k=args.tune_top_k,
        n_iter_search=args.n_iter,
        fn_cost=args.fn_cost,
        fp_cost=args.fp_cost,
        retention_offer_cost=args.retention_cost,
        retention_save_rate=args.save_rate,
        drop_satisfaction=args.drop_satisfaction,
        enable_calibration=not args.no_calibration,
    )


if __name__ == "__main__":
    try:
        cfg = parse_args()
        run_pipeline(cfg)
    except DataValidationError as val_err:
        logger.error("Veri Doğrulama Hatası: %s", val_err)
        sys.exit(1)
    except FileNotFoundError as fnf_err:
        logger.error("Dosya Bulunamadı: %s", fnf_err)
        sys.exit(1)
    except Exception as unexpected_err:
        logger.exception("Beklenmeyen hata: %s", unexpected_err)
        sys.exit(1)