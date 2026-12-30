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
- **Cluster 0 (298 districts):** Highest women's literacy (82.1%), electricity access (98.9%), clean cooking fuel (74.9%) and institutional births (95.1%). Sanitation is high (81.0%) and health insurance coverage is moderate (33.9%).
- **Cluster 1 (204 districts):** Highest health insurance coverage (62.5%, about double that of every other cluster). Near-universal electricity (97.9%) and high institutional births (91.5%). Literacy (72.5%) and sanitation (69.8%) are in the middle, and clean cooking fuel is 43.0%.
- **Cluster 2 (174 districts):** Lowest literacy (61.8%), sanitation (56.5%), electricity access (93.0%) and health insurance coverage (26.4%). Clean cooking fuel is low (35.1%) and institutional births are 80.9%.
- **Cluster 3 (31 districts):** Lowest institutional births (52.7%, far below the other clusters, which are 80.9-95.1%) and lowest clean cooking fuel (33.4%). Highest sanitation (85.4%) and high literacy (81.8%), with electricity at 95.5% and health insurance at 32.4%.

Cluster sizes and values come from `Outputs/district_cluster_assignments.csv` and `Outputs/cluster_profiles.csv`; "highest" and "lowest" are relative to the four clusters.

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
