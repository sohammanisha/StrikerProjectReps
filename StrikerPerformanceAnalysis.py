# Import the warnings module to manage and suppress system alerts
import warnings
# Import Counter from the collections library for frequency counting tasks
from collections import Counter
# Import the pyplot module from matplotlib for data visualization control
import matplotlib.pyplot as plt
# Import the numpy library for high-performance array and numerical processing
import numpy as np
# Import the pandas library for structured data frame manipulation and analysis
import pandas as pd
# Import the seaborn library for advanced statistical data visualizations
import seaborn as sns
# Import the stats module from scipy to conduct hypothesis tests and regressions
from scipy import stats
# Import the KMeans algorithm from sklearn to perform cluster segmentation
from sklearn.cluster import KMeans
# Import SimpleImputer from sklearn to handle missing value replacement
from sklearn.impute import SimpleImputer
# Import LogisticRegression from sklearn to build the classification model
from sklearn.linear_model import LogisticRegression
# Import performance evaluation metrics from sklearn to score predictions
from sklearn.metrics import accuracy_score, confusion_matrix
# Import train_test_split from sklearn to partition data into subsets
from sklearn.model_selection import train_test_split
# Import LabelEncoder and StandardScaler from sklearn for data preprocessing
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --- CONFERENCE UPGRADE DEPENDENCIES ---
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
import shap

# Deactivate warning alerts to ensure clean console and notebook output logs
warnings.filterwarnings("ignore")

# Define the absolute local file path where the spreadsheet dataset is stored
file_path = "C:/Users/Manisha/Documents/personal/javaInterviewPrep/DataScience_Udemy/Datasets/Strikers_performance.xlsx"
# Execute pandas excel reader to ingest the workbook dataset into memory
df = pd.read_excel(file_path)
# Output confirmation statement along with the structural dimensions of data
print("Dataset loaded successfully. Shape:", df.shape)

# Filter and extract column identifiers containing numeric data types
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# Filter and extract column identifiers containing non-numeric/string data types
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

# Verify if the primary key column is present inside the numeric list
if "Striker_ID" in num_cols:
    # Remove the unique tracking identifier from the automated imputation list
    num_cols.remove("Striker_ID")

# Initialize the numerical data imputer using the historical median strategy
num_imputer = SimpleImputer(strategy="median")
# Check if there are any valid numerical columns available for processing
if num_cols:
    # Compute medians and replace missing values across numerical columns in place
    df[num_cols] = num_imputer.fit_transform(df[num_cols])

# Initialize the nominal data imputer using the mode strategy
cat_imputer = SimpleImputer(strategy="most_frequent")
# Check if there are any valid categorical columns available for processing
if cat_cols:
    # Compute modes and replace missing values across categorical columns in place
    df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# Define the precise list of features requiring conversion to integer types
int_target_vars = [
    "Goals Scored",
    "Assists",
    "Shots on Target",
    "Movement off the Ball",
    "Hold-up Play",
    "Aerial Duels Won",
    "Defensive Contribution",
    "Big Game Performance",
    "Impact on Team Performance",
    "Off-field Conduct",
]

# Iterate through each column designated for data type conversion
for col in int_target_vars:
    # Confirm that the specific column exists within the dataframe structure
    if col in df.columns:
        # Cast the values of the column to formal integer structures
        df[col] = df[col].astype(int)

# Print header section for the descriptive summary output
print("\n--- Descriptive Analysis ---")
# Generate summary statistics for numeric features and round to two decimals
descriptive_summary = df.describe().round(2)
# Output the complete rounded descriptive table to the console screen
print(descriptive_summary)

# Initialize a matplotlib figure canvas with explicit width and height options
plt.figure(figsize=(14, 6))

# Define the left layout segment within a one-row, two-column plot matrix
plt.subplot(1, 2, 1)
# Calculate the total value frequencies for each category of footedness
foot_counts = df["Footedness"].value_counts()
# Draw a pie chart using the value frequencies and apply percent labeling
plt.pie(
    foot_counts,
    labels=foot_counts.index,
    autopct="%1.2f%%",
    startangle=90,
    colors=sns.color_palette("pastel"),
)
# Assign a descriptive title to the completed pie chart visualization
plt.title("Percentage Distribution of Footedness")

# Define the right layout segment within a one-row, two-column plot matrix
plt.subplot(1, 2, 2)
# Draw a seaborn countplot measuring nationality on the horizontal axis
sns.countplot(data=df, x="Nationality", hue="Footedness", palette="Set2")
# Assign a descriptive title to the categorical distribution visualization
plt.title("Distribution of Footedness Across Nationalities")
# Pivot the horizontal label marks by forty-five degrees to avoid overlap
plt.xticks(rotation=45)
# Automatically scale and fit chart parameters cleanly within canvas bounds
plt.tight_layout()
# Export and save the finalized visualization dashboard to a physical image file
plt.savefig("C:/Users/Manisha/Documents/personal/javaInterviewPrep/DataScience_Udemy/Datasets/footedness_analysis_dashboard.png", dpi=300)

# Print header section for the statistical hypothesis testing output
print("\n--- Statistical Analysis ---")

# Compute the mean number of goals scored after grouping records by nationality
top_nat_goals = df.groupby("Nationality")["Goals Scored"].mean().sort_values(ascending=False)
# Display a text prompt introducing the nationality ranking output
print("Average Goals Scored by Nationality:")
# Print the ordered list of mean goals scored by country rounded to two decimals
print(top_nat_goals.round(2))
# Print the specific country occupying index position zero with the highest mean
print(f"\n=> Nationality with highest average goals: {top_nat_goals.index[0]} ({top_nat_goals.iloc[0]:.2f})\n")

# Verify if the explicit column representing shots taken is within the data
if "Shots Taken" in df.columns:
    # Compute conversion rate by dividing goals scored by total shots taken
    df["Conversion Rate"] = df["Goals Scored"] / df["Shots Taken"]
    # Group by foot preference and evaluate the mean conversion rate metric
    avg_conv_foot = df.groupby("Footedness")["Conversion Rate"].mean().round(4)
    # Print the resulting breakdown of conversion capabilities by foot type
    print(f"Average Conversion Rate by Footedness:\n{avg_conv_foot}\n")
# Execute fallback logic if the explicit column is missing from the file
else:
    # Compute conversion rate proxy by dividing goals scored by shots on target
    df["Conversion Rate"] = df["Goals Scored"] / df["Shots on Target"]
    # Group by foot preference and evaluate the mean proxy conversion rate metric
    avg_conv_foot = df.groupby("Footedness")["Conversion Rate"].mean().round(4)
    # Print the resulting proxy conversion breakdown to the terminal console
    print(f"Average Conversion Rate by Footedness (Goals / Shots on Target):\n{avg_conv_foot}\n")

# Display introductory text for the variance evaluation assumptions phase
print("Checking ANOVA Assumptions for Consistency Rates:")
# Extract an array containing all unique nationality strings present in data
unique_nationalities = df["Nationality"].unique()
# Construct a list of series tracking consistency rates for each country group
groups = [df[df["Nationality"] == nat]["Consistency"] for nat in unique_nationalities]

# Run a list comprehension extracting Shapiro normality p-values for large groups
shapiro_p_values = [stats.shapiro(g)[1] for g in groups if len(g) >= 3]
# Identify the minimum p-value among all evaluated normality checks
min_shapiro_p = min(shapiro_p_values) if shapiro_p_values else 0
# Run Levene's test across all groups to verify equal variance distribution
levene_p = stats.levene(*groups)[1]

# Display the minimum normality p-value obtained from the Shapiro tests
print(f" -> Shapiro-Wilk Normality test (min p-value across groups): {min_shapiro_p:.4f}")
# Display the homoscedasticity p-value obtained from Levene's validation test
print(f" -> Levene's Test for Homogeneity of Variances p-value: {levene_p:.4f}")

# Check if both normality and equal variance parameters cross the alpha threshold
if min_shapiro_p > 0.05 and levene_p > 0.05:
    # Execute parametric One-Way ANOVA since all prerequisites are satisfied
    anova_stat, anova_p = stats.f_oneway(*groups)
    # Display the parametric test F-statistic and corresponding significance p-value
    print(f"Assumptions met. Parametric One-Way ANOVA Result -> Stat: {anova_stat:.4f}, p-value: {anova_p:.4f}")
# Diverge to non-parametric pipeline if any testing assumption is violated
else:
    # Execute non-parametric Kruskal-Wallis test on the grouped distribution lists
    kruskal_stat, kruskal_p = stats.kruskal(*groups)
    # Display the non-parametric test statistic and corresponding p-value
    print(f"Assumptions violated. Falling back to Non-parametric Kruskal-Wallis Result -> Stat: {kruskal_stat:.4f}, p-value: {kruskal_p:.4f}")

# Display introductory text for the correlation validation assumptions phase
print("\nChecking Correlation Assumptions (Normality):")
# Run a Shapiro-Wilk normality evaluation specifically on the Hold-up Play feature
shapiro_hold = stats.shapiro(df["Hold-up Play"])[1]
# Run a Shapiro-Wilk normality evaluation specifically on the Consistency feature
shapiro_const = stats.shapiro(df["Consistency"])[1]
# Output the calculated normality p-value score for the Hold-up Play vector
print(f" -> Hold-up Play Normality p-value: {shapiro_hold:.4f}")
# Output the calculated normality p-value score for the Consistency vector
print(f" -> Consistency Normality p-value: {shapiro_const:.4f}")

# Check if both features show normal distributions above alpha level of five percent
if shapiro_hold > 0.05 and shapiro_const > 0.05:
    # Calculate linear Pearson product-moment correlation coefficient and p-value
    corr_val, corr_p = stats.pearsonr(df["Hold-up Play"], df["Consistency"])
    # Print the resulting parametric Pearson coefficient alongside its p-value
    print(f"Pearson Correlation Coefficient: {corr_val:.4f}, p-value: {corr_p:.4f}")
# Fall back to robust rank correlation if normality assumptions fail
else:
    # Calculate non-parametric Spearman rank correlation coefficient and p-value
    corr_val, corr_p = stats.spearmanr(df["Hold-up Play"], df["Consistency"])
    # Print the non-parametric Spearman rank metric alongside its p-value
    print(f"Spearman Correlation Coefficient (Non-parametric): {corr_val:.4f}, p-value: {corr_p:.4f}")

# Display introductory text for the linear regression modeling phase
print("\nEvaluating Regression Influence:")
# Calculate ordinary least-squares regression metrics between the variables
slope, intercept, r_val, p_val, std_err = stats.linregress(df["Hold-up Play"], df["Consistency"])
# Output the calculated directional coefficient slope of the regression line
print(f" -> Linear Regression Slope: {slope:.4f}")
# Output the calculated regression hypothesis significance p-value metric
print(f" -> Regression Significance (p-value): {p_val:.4f}")
# Check if the calculated regression p-value falls below the significance line
if p_val < 0.05:
    # Print conclusion confirming that a statistically meaningful impact exists
    print(" -> Conclusion: Hold-up play significantly influences consistency rate.")
# Execute alternative block if the relationship is statistically insignificant
else:
    # Print conclusion confirming that no statistically meaningful impact exists
    print(" -> Conclusion: Hold-up play does not significantly influence consistency rate.")

# Define the explicit collection of features contributing to the metric sum
contrib_cols = [
    "Goals Scored",
    "Assists",
    "Shots on Target",
    "Dribbling Success",
    "Aerial Duels Won",
    "Defensive Contribution",
    "Big Game Performance",
    "Consistency",
]
# Isolate feature strings from the list that exist in the workbook data frame
valid_contrib_cols = [col for col in contrib_cols if col in df.columns]

# --- [Conference Setup] Step 1: Complex/Normalized Feature Engineering ---
print("\n--- [Conference Setup] Step 1: Complex/Normalized Feature Engineering ---")
if "Shots on Target" in df.columns and "Goals Scored" in df.columns:
    df["Shot Efficiency Metric"] = df["Goals Scored"] / (df["Shots on Target"] + 0.1)
if "Assists" in df.columns and "Dribbling Success" in df.columns:
    df["Playmaking Index"] = (df["Assists"] * 0.6) + (df["Dribbling Success"] * 0.4)

# Original baseline feature calculation retained
df["Total contribution score"] = df[valid_contrib_cols].sum(axis=1)

# Initialize a clean instance of LabelEncoder for the foot preference feature
le_foot = LabelEncoder()
# Fit encoder and overwrite Footedness strings with transformed integer tokens
df["Footedness"] = le_foot.fit_transform(df["Footedness"].astype(str))

# Scan data frame column array to find any string mapping to marital keywords
marital_col = [col for col in df.columns if "marital" in col.lower()]
# Confirm whether a marital status configuration target column was discovered
if marital_col:
    # Initialize a clean instance of LabelEncoder for marital status properties
    le_marital = LabelEncoder()
    # Fit encoder and overwrite original values with transformed integer tokens
    df[marital_col[0]] = le_marital.fit_transform(df[marital_col[0]].astype(str))

# Execute one-hot encoding on Nationality and append dummy columns to data frame
df = pd.get_dummies(df, columns=["Nationality"], drop_first=False)

# Compile a baseline list of strings representing tracking indices or targets
drop_cols = ["Striker_ID", "Conversion Rate", "Strikers types"]
# Remove baseline identifiers and targets to isolate pure features for clustering
X_cluster = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")

# Force filter clustering feature matrix to drop non-numeric structural columns
X_cluster = X_cluster.select_dtypes(include=[np.number])

# Initialize an empty list tracking the within-cluster sum of squares variance
wcss = []
# Establish a definitive iteration sequence measuring cluster numbers one through ten
k_range = range(1, 11)
# Loop systematically through each distinct value in the cluster range sequence
for k in k_range:
    # Instantiate a KMeans algorithm structure parameterized to the iteration index
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    # Train the parameterized model on the filtered clustering feature matrix
    kmeans.fit(X_cluster)
    # Extract structural inertia variance and append it to the tracking list
    wcss.append(kmeans.inertia_)

# Instantiate a clean matplotlib figure space measuring six by four inches
plt.figure(figsize=(6, 4))
# Generate a dotted line graph illustrating cluster number against WCSS variance
plt.plot(k_range, wcss, marker="o", linestyle="--", color="b")
# Apply a descriptive title to the generated cluster evaluation visualization
plt.title("Elbow Chart for Optimal Clusters")
# Establish a clear label designation on the horizontal axis mapping cluster counts
plt.xlabel("Number of Clusters (k)")
# Establish a clear label designation on the vertical axis mapping inertia error
plt.ylabel("WCSS")
# Implement a vertical indicator line at position two as mandated by specification
plt.axvline(x=2, color="red", linestyle=":", label="Elbow Breakpoint (K=2)")
# Display chart legend describing the added vertical breakpoint identifier line
plt.legend()
# Export and save the finalized elbow evaluation plot to a physical file image
plt.savefig("C:/Users/Manisha/Documents/personal/javaInterviewPrep/DataScience_Udemy/Datasets/clustering_elbow_chart.png", dpi=300)

# Instantiate the optimal KMeans configuration containing exactly two cluster hubs
optimal_kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
# Extract generated cluster indices and record them inside a new column variable
df["Clusters"] = optimal_kmeans.fit_predict(X_cluster)

# Evaluate the conditional average of the contribution feature grouped by cluster
cluster_means = df.groupby("Clusters")["Total contribution score"].mean()
# Print out the calculated cluster performance score averages to the console
print(f"\nAverage Total Contribution Score by Cluster:\n{cluster_means.round(2)}")

# --- [Conference Setup] Step 2: Unsupervised Structural Validation ---
print("\n--- [Conference Setup] Step 2: Unsupervised Structural Validation ---")
sil_score = silhouette_score(X_cluster, df["Clusters"])
db_score = davies_bouldin_score(X_cluster, df["Clusters"])
print(f" -> Silhouette Coefficient Score: {sil_score:.4f} (Higher is better)")
print(f" -> Davies-Bouldin Structural Index: {db_score:.4f} (Lower is better)")

# Generate topological dimensionality reduction (t-SNE) for cluster visual confirmation
print(" -> Constructing t-SNE topological mapping projection...")
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_cluster)-1))
X_tsne = tsne.fit_transform(X_cluster)
plt.figure(figsize=(6, 5))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=df["Clusters"], cmap="bwr", alpha=0.6, edgecolors="k")
plt.title("t-SNE Projection of Striker Performance Separation")
plt.savefig("strikers_tsne_cluster_separation.png", dpi=300)

# FIX: Map cluster index 0 to 'Best strikers' and 1 to 'Regular strikers' strictly per instructions
tag_map = {0: "Best strikers", 1: "Regular strikers"}
# Apply the explicit structural map to create the new classification string labels
df["Strikers types"] = df["Clusters"].map(tag_map)

# Extract and remove the intermediate raw cluster index column from data frame
df.drop(columns=["Clusters"], inplace=True)

# Define binary mapping targets to convert text definitions into numerical indicators
binary_type_map = {"Best strikers": 1, "Regular strikers": 0}
# Overwrite string text classes with binary units (Best=1, Regular=0)
df["Strikers types"] = df["Strikers types"].map(binary_type_map)

# Isolate columns to drop from the independent variable feature matrix
ml_drops = ["Striker_ID", "Strikers types", "Conversion Rate"]
# Construct the machine learning input feature matrix by dropping targets and IDs
X_ml = df.drop(columns=[col for col in ml_drops if col in df.columns], errors="ignore")
# Enforce a strict numerical sweep to isolate clean float/integer input values
X_ml = X_ml.select_dtypes(include=[np.number])
# Isolate the binary encoded striker type targets into dependent vector y
y_ml = df["Strikers types"]

# Divide input array and target series into eighty-twenty training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_ml, y_ml, test_size=0.2, random_state=42
)

# Convert training data matrix values to float to prevent computing format bugs
X_train = X_train.astype(float)
# Convert testing data matrix values to float to prevent computing format bugs
X_test = X_test.astype(float)

# Instantiate an instance of StandardScaler to normalize feature distributions
scaler = StandardScaler()
# Compute descriptive normal profiles and transform training set inputs
X_train_scaled = scaler.fit_transform(X_train)
# Apply computed normal transformation scaling maps directly to validation set inputs
X_test_scaled = scaler.transform(X_test)

# Instantiate a LogisticRegression model set with a static random behavior seed
log_model = LogisticRegression(random_state=42)
# Train model coefficients using the normalized training feature configurations
log_model.fit(X_train_scaled, y_train)

# Feed validation inputs into trained model to compile predictive output states
y_pred = log_model.predict(X_test_scaled)
# Match predictive validation output states against verified target variables
accuracy = accuracy_score(y_test, y_pred)
# Display computed prediction validation accuracy scaled into a percentage form
print(f"\nLogistic Regression Accuracy: {accuracy * 100:.2f}%")

# Generate classification verification matrices matching ground truths to estimates
cm = confusion_matrix(y_test, y_pred)

# Instantiate a visualization box space mapping out evaluation performance results
plt.figure(figsize=(5, 4))
# Build a seaborn visual heat map illustration mapping the confusion matrix cells
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Regular Strikers (0)", "Best Strikers (1)"],
    yticklabels=["Regular Strikers (0)", "Best Strikers (1)"],
)
# Assign a descriptive title to the finalized validation evaluation heatmap
plt.title("Strikers Type Confusion Matrix")
# Append labels to the vertical visualization axis designating ground truth metrics
plt.ylabel("Actual Strikers Type")
# Append labels to the horizontal visualization axis designating predicted outputs
plt.xlabel("Predicted Strikers Type")
# Export and save the confusion evaluation matrix layout directly to local storage
plt.savefig("C:/Users/Manisha/Documents/personal/javaInterviewPrep/DataScience_Udemy/Datasets/strikers_confusion_matrix.png", dpi=300)

# ==============================================================================
# 8. DECISION TREE CLASSIFICATION MODEL
# ==============================================================================
# Instantiate a DecisionTreeClassifier algorithm structure restricted to a max depth of 5
dt_model = DecisionTreeClassifier(random_state=42, max_depth=5)
# Train the decision tree model using the numerical training split partitions
dt_model.fit(X_train, y_train)

# Pass test inputs into the trained decision tree to compile predictive values
y_pred_dt = dt_model.predict(X_test)
# Score the decision tree performance against validation ground truth targets
accuracy_dt = accuracy_score(y_test, y_pred_dt)
# Print the final calculated accuracy score for the decision tree model
print(f"\nDecision Tree Classifier Accuracy: {accuracy_dt * 100:.2f}%")

# Construct a classification performance matrix utilizing the tree predictions
cm_dt = confusion_matrix(y_test, y_pred_dt)

# Establish a fresh visualization plot area measuring five by four inches
plt.figure(figsize=(5, 4))
# Draw a seaborn heat map representing the decision tree confusion elements
sns.heatmap(
    cm_dt,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Regular Strikers (0)", "Best Strikers (1)"],
    yticklabels=["Regular Strikers (0)", "Best Strikers (1)"],
)
# Assign a distinct visual header title to the tree confusion plot display
plt.title("Decision Tree Type Confusion Matrix")
# Set a descriptive title text parameter on the vertical chart axis
plt.ylabel("Actual Strikers Type")
# Set a descriptive title text parameter on the horizontal chart axis
plt.xlabel("Predicted Strikers Type")
# Save the final decision tree confusion matrix image profile directly to a file
plt.savefig("strikers_decision_tree_matrix.png", dpi=300)
# Force the interface to display the decision tree classification chart
plt.show()

# Extract and pair feature names with their structural importance scores
importances = pd.Series(dt_model.feature_importances_, index=X_ml.columns)
# Sort the features in descending order of their impact on the tree
sorted_importances = importances.sort_values(ascending=False)
# Output the sorted feature importance rankings directly to the console
print("\n--- Decision Tree Feature Importances ---")
print(sorted_importances.head(5))

# --- [Conference Setup] Step 3: Benchmarking Ensemble Models & Stratified CV ---
print("\n--- [Conference Setup] Step 3: Benchmarking Ensemble Models & Stratified CV ---")
xgb_model = xgb.XGBClassifier(random_state=42, max_depth=4, eval_metric="logloss")
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)
print(f" -> Benchmarked XGBoost Test Accuracy: {accuracy_score(y_test, xgb_preds) * 100:.2f}%")

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(xgb_model, X_ml, y_ml, cv=cv_strategy, scoring="accuracy")
print(f" -> Stratified 5-Fold CV Cross-Validation Mean Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

print("\n--- [Conference Setup] Step 4: Shapley Additive Explanations (XAI) ---")
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_test)

plt.figure(figsize=(8, 5))
shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP Diagnostic Interpretation Matrix for Model Decisions", fontsize=12)
plt.tight_layout()
plt.savefig("strikers_shap_explainable_ai.png", dpi=300)
print(" -> Successfully exported strikers_shap_explainable_ai.png visualization to path.")


# ==============================================================================
# PROPOSED PARALLEL PIPELINE FOR CONFERENCE PAPER EXPLOIT FIXES
# ==============================================================================
print("\n=== STARTING PROPOSED PIPELINE EXPERIMENTS (NO DATA LEAKAGE SHORTS) ===")

# Create a clean subset of feature matrices completely excluding manual summation targets
X_proposed = X_ml.drop(columns=["Total contribution score"], errors="ignore")
# Print out confirmation layout mapping the shape change after dropping the leakage column
print(f" -> Modified feature space dimension for proposed model: {X_proposed.shape}")

# Re-partition features into independent training/validation cuts without leakage properties
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_proposed, y_ml, test_size=0.2, random_state=42
)

# Cast training variables into clean standard floats to avoid framework calculation mismatches
X_train_p = X_train_p.astype(float)
# Cast validation variables into clean standard floats to avoid framework calculation mismatches
X_test_p = X_test_p.astype(float)

# Initialize a clean standardizing scaling tool to balance input feature spreads
scaler_p = StandardScaler()
# Compute means and distributions to normalize the newly filtered features matrix
X_train_p_scaled = scaler_p.fit_transform(X_train_p)
# Map out the exact normalization parameter configurations onto the evaluation test array
X_test_p_scaled = scaler_p.transform(X_test_p)

# Build a robust optimized ensemble Gradient Boosting instance for the true attributes test
xgb_proposed = xgb.XGBClassifier(random_state=42, max_depth=4, n_estimators=150, eval_metric="logloss")
# Train the proposed model strategy exclusively using non-leaked athlete performance metrics
xgb_proposed.fit(X_train_p, y_train_p)

# Map the validation features matrix across the newly optimized ensemble layout rules
y_pred_xgb_p = xgb_proposed.predict(X_test_p)
# Calculate true non-leaked accuracy scores using verified classification metrics
accuracy_xgb_p = accuracy_score(y_test_p, y_pred_xgb_p)
# Print out realistic validation performance tracking percentages to console output logs
print(f" -> Proposed Leakage-Free XGBoost Model Accuracy: {accuracy_xgb_p * 100:.2f}%")

# Initialize a stratified K-Fold loop validation scheme to protect against testing bias
cv_strategy_p = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Execute comprehensive cross-validation loops to track average predictive reliability
cv_scores_p = cross_val_score(xgb_proposed, X_proposed, y_ml, cv=cv_strategy_p, scoring="accuracy")
# Output the real statistical accuracy variance summary numbers onto the display window
print(f" -> Proposed Pipeline Stratified Mean Cross-Validation: {cv_scores_p.mean() * 100:.2f}% (+/- {cv_scores_p.std() * 100:.2f}%)")

# Initialize a new game-theory validation tool instance for leakage-free models
explainer_p = shap.TreeExplainer(xgb_proposed)
# Extract underlying feature impact weights calculated against the evaluation partition
shap_values_p = explainer_p(X_test_p)

# Instantiate a clean matplotlib charting interface workspace measuring eight by five inches
plt.figure(figsize=(8, 5))
# Create an advanced game-theory summary plot to rank true natural metric drivers
shap.summary_plot(shap_values_p, X_test_p, show=False)
# Apply an academic summary header context over the generated diagram visualization
plt.title("SHAP Feature Impact Breakdown for Proposed Non-Leaked Pipeline Model", fontsize=12)
# Compress spacing elements neatly to ensure crisp clean chart layout borders
plt.tight_layout()
# Export and save the finalized true explainable AI chart to a separate disk image file
plt.savefig("proposed_pipeline_shap_explainable_ai.png", dpi=300)
# Confirm that the leakage-free visual evaluation resource was safely saved to disk
print(" -> Successfully exported proposed_pipeline_shap_explainable_ai.png visualization to path.")

# Print final statement confirming complete processing execution without faults
print("\n--- Project Execution Complete ---")