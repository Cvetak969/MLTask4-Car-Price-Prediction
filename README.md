
# Predviđanje cena polovnih automobila – Regresioni modeli

## 1. Opis projekta

Cilj projekta je razvoj modela mašinskog učenja za predviđanje cena polovnih automobila na osnovu njihovih karakteristika.

Projekat obuhvata analizu podataka, čišćenje i pripremu skupa podataka, kreiranje novih karakteristika, treniranje različitih regresionih modela, evaluaciju i poređenje njihovih performansi.

## 2. Skup podataka

Korišćen je skup podataka `cars.csv`, koji sadrži informacije o polovnim automobilima.

Podaci obuhvataju sledeće karakteristike:
- proizvođač i model automobila;
- godina proizvodnje;
- stanje automobila;
- pređena kilometraža;
- zapremina motora;
- tip goriva;
- boja;
- tip menjača;
- pogonska jedinica;
- segment automobila.

Ciljna promenljiva je `priceUSD`, odnosno cena automobila izražena u američkim dolarima.

Nakon uklanjanja dupliranih redova, skup podataka sadrži 56.157 zapisa.

## 3. Priprema podataka

U okviru pripreme podataka izvršeni su:
- pregled strukture i kvaliteta podataka;
- provera nedostajućih vrednosti;
- uklanjanje dupliranih zapisa;
- kreiranje novih karakteristika;
- podela podataka na trening i test skup.

Kreirane su sledeće dodatne karakteristike:
- `car_age` – starost automobila;
- `mileage_per_year` – prosečna kilometraža po godini;
- `engine_volume_liters` – zapremina motora izražena u litrima;
- `is_newer_car` – indikator novijeg automobila;
- `is_high_mileage` – indikator velike kilometraže;
- `brand_model` – kombinacija proizvođača i modela.

Podaci su podeljeni u odnosu 80:20, uz korišćenje `random_state=42`.

Numeričke karakteristike obrađene su median imputacijom i standardizacijom, dok su kategorijske karakteristike obrađene imputacijom i One-Hot Encoding metodom.

## 4. Korišćeni regresioni modeli

Ispitani su sledeći modeli:
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor
5. LinearSVR
6. MLPRegressor – neuronska mreža

## 5. Evaluacija modela

Performanse modela procenjene su pomoću sledećih metrika:
- MAE – srednja apsolutna greška;
- MSE – srednja kvadratna greška;
- RMSE – koren srednje kvadratne greške;
- R² – koeficijent determinacije.

### Rezultati poređenja

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 2005.65 | 4129.85 | 0.7459 |
| Decision Tree | 1332.12 | 3386.09 | 0.8292 |
| Random Forest | 1186.34 | 3283.75 | 0.8393 |
| Gradient Boosting | 1516.36 | 3025.35 | 0.8636 |
| LinearSVR | 2361.59 | 5804.10 | 0.4981 |
| MLPRegressor | 1033.27 | 2657.99 | 0.8947 |

## 6. Izbor najboljeg modela

Najbolje rezultate ostvario je MLPRegressor, model zasnovan na veštačkoj neuronskoj mreži.

Njegove performanse:
- MAE: 1033.27 USD
- MSE: 7.064.929,33
- RMSE: 2657.99 USD
- R²: 0.8947

Model objašnjava približno 89,47% varijabilnosti cena u test skupu.

Konačni model sačuvan je pomoću biblioteke Joblib u fajlu:

`models/best_car_price_model.joblib`

## 7. Struktura projekta

```text
MLTask4/
│
├── data/
│   └── cars.csv
│
├── models/
│   ├── best_car_price_model.joblib
│   └── model_comparison.csv
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── compare_models.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 8. Instalacija i pokretanje

Kloniranje repozitorijuma:

```bash
git clone URL_REPOZITORIJUMA
```

Instalacija potrebnih biblioteka:

```bash
pip install -r requirements.txt
```

Treniranje modela:

```bash
python src/train_model.py
```

Evaluacija modela:

```bash
python src/evaluate_model.py
```

Poređenje regresionih modela:

```bash
python src/compare_models.py
```

## 9. Zaključak

Na osnovu sprovedenih eksperimenata utvrđeno je da izbor algoritma značajno utiče na preciznost predviđanja cena polovnih automobila.

MLPRegressor ostvario je najbolje rezultate među ispitivanim modelima. Rezultati pokazuju da kombinacija kvalitetne pripreme podataka, kreiranja novih karakteristika i odgovarajućeg regresionog algoritma može doprineti uspešnom predviđanju cena polovnih automobila.

Projekat je omogućio praktičnu primenu postupaka mašinskog učenja, od istraživačke analize podataka do treniranja, evaluacije i čuvanja konačnog modela.
```
