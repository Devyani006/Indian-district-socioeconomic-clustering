# Grouping Indian Districts by Socio-Economic and Health Indicators

This project uses K-Means clustering, the Elbow Method, and PCA to explore similarities among Indian districts using NFHS-5 (2019–2021) district indicators.

## Important scope note
The provided NFHS-5 district factsheet does not contain direct district-level income. Electricity access and clean cooking fuel are used only as household living-standard proxies, not as income. The literacy variable is women aged 15–49 who are literate, not overall district literacy.

The file `PCA_HL_2011_Release.xls` was reviewed but intentionally excluded: the Census catalogue identifies it as the Primary Census Abstract for **houseless** households and individuals, so it cannot provide district-wide literacy rates for the general population.

## Files
- `Indian_Districts_KMeans_PCA.ipynb` — complete Google Colab notebook.
- `data/NFHS_5_India_Districts_Factsheet_Data.xls` — NFHS-5 district factsheet source workbook.
- `requirements.txt` — Python dependencies.

## Run in Google Colab
1. Open https://colab.research.google.com/
2. Upload `Indian_Districts_KMeans_PCA.ipynb`.
3. Run cells from top to bottom.
4. When prompted, upload `data/NFHS_5_India_Districts_Factsheet_Data.xls`.
5. Inspect the Elbow graph and set `CHOSEN_K` to a defensible value before running the final clustering cells.
6. Review the cluster profiles and PCA explained-variance output before writing conclusions.

## Data sources
1. MoHFW, Government of India & IIPS, NFHS-5 India Districts Factsheets Data (Provisional):  
   https://data.gov.in/catalog/national-family-health-survey-5-nfhs-5-india-districts-factsheet-data-provisional
2. NFHS-5 official survey information:  
   https://www.nfhsiips.in/nfhsuser/nfhs5.php
3. Census of India, PCA HS: Primary Census Abstract Data for Houseless (2011), reviewed but excluded from district-wide analysis:  
   https://censusindia.gov.in/nada/index.php/catalog/5047

Attribute NFHS-5 data to the Ministry of Health and Family Welfare and IIPS. Refer to the source catalogue for applicable reuse terms.
