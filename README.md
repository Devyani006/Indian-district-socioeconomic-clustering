# Grouping Indian Districts by Socio-Economic and Health Indicators

## Overview
This project applies unsupervised machine learning (K-Means Clustering) to group Indian districts based on comparable socio-economic, sanitation, and healthcare indicators. By identifying clusters of districts with similar development profiles, this analysis aims to support evidence-informed policy planning and resource allocation.

## Problem Statement
India's vast geographic and demographic diversity makes uniform policy implementation challenging. Identifying regions with similar socio-economic and health profiles allows for targeted interventions. This project clusters districts using data from the National Family Health Survey-5 (NFHS-5).

## Dataset
- **Source:** Ministry of Health and Family Welfare (MoHFW), Government of India, and International Institute for Population Sciences (IIPS).
- **Survey:** National Family Health Survey-5 (NFHS-5), 2019–2021 (Provisional District Factsheets).
- **Link:** [Open Government Data Platform India](https://data.gov.in/catalog/national-family-health-survey-5-nfhs-5-india-districts-factsheet-data-provisional)

### Data Dictionary (Selected Features)
1. **Women literacy (15-49, %):** Percentage of women age 15-49 who are literate.
2. **Improved sanitation (%):** Population living in households using an improved sanitation facility.
3. **Electricity access (%):** Population living in households with electricity.
4. **Clean cooking fuel (%):** Households using clean fuel for cooking.
5. **Health insurance coverage (%):** Households with any usual member covered under a health insurance/financing scheme.
6. **Institutional births (%):** Institutional births in the 5 years preceding the survey.

## Methodology
1. **Data Preprocessing:** Handled missing values via median imputation. Standardized features using `StandardScaler` to ensure equal weight for all indicators.
2. **Clustering:** Applied **K-Means Clustering**. The optimal number of clusters (`K=4`) was determined using the **Elbow Method**.
3. **Dimensionality Reduction:** Used **Principal Component Analysis (PCA)** to reduce the 6-dimensional feature space into 2 dimensions for visualization. The first two principal components explain **62.36%** of the total variance.

## Key Findings (K=4 Clusters)
- **Cluster 0 (High Development):** High literacy, sanitation, electricity, and institutional births.
- **Cluster 1 (Moderate Development, High Insurance):** Moderate indicators but notably high health insurance coverage.
- **Cluster 2 (Lower-Middle Development):** Below-average performance across most socio-economic and health indicators.
- **Cluster 3 (Vulnerable/Low Development):** Lowest access to electricity, clean cooking fuel, and institutional births, requiring urgent policy intervention.

## Technologies Used
- **Python 3**
- **Pandas & NumPy** (Data Manipulation)
- **Scikit-Learn** (K-Means, PCA, StandardScaler)
- **Matplotlib & Seaborn** (Data Visualization)

## Streamlit Dashboard
An interactive dashboard (`app.py`) built with Streamlit and Plotly visualises the notebook results. It reads the precomputed files in `Outputs/` and does **not** retrain any model.

Pages: Overview, District Explorer, Cluster Analysis, Socioeconomic Analysis, District Comparison (with CSV download).

### Project Structure
```
app.py                                  # Streamlit dashboard
requirements.txt                        # Dashboard dependencies (used by Streamlit Cloud)
requirements-notebook.txt               # Extra dependencies for the notebook
Indian_Districts_KMeans_PCA.ipynb       # Analysis pipeline
data/                                   # Raw NFHS-5 / Census files
Outputs/
  district_cluster_assignments.csv      # Indicators + K-Means cluster per district
  district_pca_coordinates.csv          # PC1 / PC2 per district
  cluster_profiles.csv                  # Mean indicators per cluster
```

### Run Locally
```bash
git clone https://github.com/Devyani006/Indian-district-socioeconomic-clustering.git
cd Indian-district-socioeconomic-clustering
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501.

### Deploy on Streamlit Community Cloud
1. Push the repository to GitHub (`app.py`, `requirements.txt` and the three CSVs in `Outputs/` must be committed).
2. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
3. Select the repository, branch `main` and main file path `app.py`.
4. Click **Deploy**.

## Re-running the Notebook
1. `pip install -r requirements-notebook.txt`
2. Keep the NFHS-5 data in `data/` and run all cells of the notebook to regenerate `Outputs/`.
## Limitations
- The literacy indicator represents women aged 15-49, which serves as a proxy for household education but does not capture male or elderly literacy rates.
- Data is provisional as per the NFHS-5 factsheet release.
