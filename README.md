# Telco-Churn-Musteri-Kaybi-Tahmini
Bu projede amacım 4 farklı derin öğrenme modelini test ederek müşteri kaybı tahminini gerçekleştirmektir.  Bunları sırasıyla 6 farklı machine learning algoritmasıyla beraber ( LightGBM, XGBoost, Lojistik Regresyon,LPM ve RandomForrest) test ederek hibrit mimarimi test etmektir. Test sonuçları aşağıdaki gibi olup en başarılı model **LightGBM** olmuştur. 
**Model	CV AUC (A)	Accuracy	Precision	Recall	F1	Test AUC	CV AUC (B)
Lojistik Regresyon	0.963 ± 0.003	0.893	0.752	0.890	0.815	0.965	0.934
Doğrusal Regresyon (LPM)	0.960 ± 0.004	0.916	0.888	0.781	0.831	0.960	0.927
Random Forest	0.954 ± 0.003	0.908	0.894	0.743	0.812	0.957	0.925
HistGradientBoosting	0.967 ± 0.004	0.918	0.826	0.877	0.851	0.972	0.951
XGBoost	0.970 ± 0.003	0.913	0.806	0.888	0.845	0.972	0.951
LightGBM	0.971 ± 0.003	0.924	0.847	0.872	0.859	0.976	0.957**
 
