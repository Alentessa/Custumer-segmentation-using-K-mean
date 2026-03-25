# ============================================================
#   Customer Segmentation using K-Means Clustering
#   Dataset: Built-in sample customer data
#   Visualizations: Elbow Plot, Box Plot, Histogram
# ============================================================

# ── 1. Install & Load Libraries ──────────────────────────────
packages <- c("ggplot2", "dplyr", "tidyr", "factoextra", "scales")
install_if_missing <- function(p) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
}
invisible(lapply(packages, install_if_missing))

library(ggplot2)
library(dplyr)
library(tidyr)
library(factoextra)
library(scales)


# ── 2. Create Sample Customer Dataset ────────────────────────
set.seed(42)
n <- 200

customer_data <- data.frame(
  CustomerID   = 1:n,
  Age          = c(rnorm(60, 25, 4), rnorm(70, 45, 6), rnorm(70, 60, 5)),
  Annual_Income= c(rnorm(60, 30000, 5000), rnorm(70, 65000, 8000), rnorm(70, 90000, 10000)),
  Spending_Score = c(rnorm(60, 70, 10), rnorm(70, 50, 12), rnorm(70, 30, 10)),
  Purchase_Freq  = c(rnorm(60, 15, 3), rnorm(70, 8, 2), rnorm(70, 4, 1))
)

# Clip values to realistic ranges
customer_data$Age            <- pmax(18, pmin(80, round(customer_data$Age)))
customer_data$Annual_Income  <- pmax(10000, round(customer_data$Annual_Income))
customer_data$Spending_Score <- pmax(1, pmin(100, round(customer_data$Spending_Score)))
customer_data$Purchase_Freq  <- pmax(1, round(customer_data$Purchase_Freq))

cat("Dataset Preview:\n")
print(head(customer_data))
cat("\nDimensions:", dim(customer_data), "\n")


# ── 3. Preprocess: Scale Features ────────────────────────────
features <- customer_data %>%
  select(Age, Annual_Income, Spending_Score, Purchase_Freq)

features_scaled <- scale(features)


# ── 4. VISUALIZATION 1: Elbow Plot ───────────────────────────
# Computes total within-cluster SS for k = 1 to 10
wss <- sapply(1:10, function(k) {
  kmeans(features_scaled, centers = k, nstart = 25, iter.max = 100)$tot.withinss
})

elbow_df <- data.frame(K = 1:10, WSS = wss)

p_elbow <- ggplot(elbow_df, aes(x = K, y = WSS)) +
  geom_line(color = "#2C7BB6", linewidth = 1.2) +
  geom_point(color = "#D7191C", size = 3.5) +
  geom_vline(xintercept = 3, linetype = "dashed", color = "gray40", linewidth = 0.8) +
  annotate("text", x = 3.3, y = max(wss) * 0.95,
           label = "Optimal K = 3", color = "gray30", size = 4) +
  scale_x_continuous(breaks = 1:10) +
  labs(
    title    = "Elbow Plot — Optimal Number of Clusters",
    subtitle = "Look for the 'elbow' where WSS reduction slows down",
    x        = "Number of Clusters (K)",
    y        = "Total Within-Cluster Sum of Squares"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title    = element_text(face = "bold", size = 15),
    plot.subtitle = element_text(color = "gray50"),
    panel.grid.minor = element_blank()
  )

print(p_elbow)


# ── 5. Run K-Means with K = 3 ────────────────────────────────
set.seed(42)
kmeans_model <- kmeans(features_scaled, centers = 3, nstart = 25, iter.max = 100)

customer_data$Cluster <- as.factor(kmeans_model$cluster)

# Label clusters based on income profile
cluster_means <- customer_data %>%
  group_by(Cluster) %>%
  summarise(mean_income = mean(Annual_Income), .groups = "drop") %>%
  arrange(mean_income) %>%
  mutate(Label = c("Budget Shoppers", "Mid-Range Customers", "Premium Customers"))

customer_data <- customer_data %>%
  left_join(cluster_means %>% select(Cluster, Label), by = "Cluster")

customer_data$Segment <- factor(customer_data$Label,
  levels = c("Budget Shoppers", "Mid-Range Customers", "Premium Customers"))

cat("\nCluster sizes:\n")
print(table(customer_data$Segment))


# ── 6. VISUALIZATION 2: Box Plots ────────────────────────────
# Reshape to long format for faceted box plots
box_df <- customer_data %>%
  select(Segment, Age, Annual_Income, Spending_Score, Purchase_Freq) %>%
  pivot_longer(-Segment, names_to = "Feature", values_to = "Value") %>%
  mutate(Feature = recode(Feature,
    Age            = "Age (years)",
    Annual_Income  = "Annual Income ($)",
    Spending_Score = "Spending Score (1-100)",
    Purchase_Freq  = "Purchase Frequency"
  ))

segment_colors <- c(
  "Budget Shoppers"      = "#E74C3C",
  "Mid-Range Customers"  = "#F39C12",
  "Premium Customers"    = "#2ECC71"
)

p_box <- ggplot(box_df, aes(x = Segment, y = Value, fill = Segment)) +
  geom_boxplot(outlier.shape = 21, outlier.size = 1.8,
               outlier.fill = "white", alpha = 0.85) +
  facet_wrap(~Feature, scales = "free_y", ncol = 2) +
  scale_fill_manual(values = segment_colors) +
  labs(
    title    = "Box Plot — Feature Distribution by Customer Segment",
    subtitle = "Comparing key metrics across the 3 K-Means clusters",
    x        = NULL,
    y        = "Value",
    fill     = "Segment"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title      = element_text(face = "bold", size = 15),
    plot.subtitle   = element_text(color = "gray50"),
    axis.text.x     = element_text(angle = 20, hjust = 1, size = 9),
    strip.text      = element_text(face = "bold"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

print(p_box)


# ── 7. VISUALIZATION 3: Histograms ───────────────────────────
p_hist <- ggplot(box_df, aes(x = Value, fill = Segment)) +
  geom_histogram(bins = 20, alpha = 0.75, position = "identity", color = "white") +
  facet_wrap(~Feature, scales = "free", ncol = 2) +
  scale_fill_manual(values = segment_colors) +
  labs(
    title    = "Histogram — Distribution of Features per Segment",
    subtitle = "Overlapping distributions reveal separation quality between clusters",
    x        = "Value",
    y        = "Count",
    fill     = "Segment"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title       = element_text(face = "bold", size = 15),
    plot.subtitle    = element_text(color = "gray50"),
    strip.text       = element_text(face = "bold"),
    legend.position  = "bottom",
    panel.grid.minor = element_blank()
  )

print(p_hist)


# ── 8. Segment Summary Table ──────────────────────────────────
cat("\n── Segment Profile Summary ──\n")
summary_table <- customer_data %>%
  group_by(Segment) %>%
  summarise(
    Count          = n(),
    Avg_Age        = round(mean(Age), 1),
    Avg_Income     = dollar(round(mean(Annual_Income))),
    Avg_Spending   = round(mean(Spending_Score), 1),
    Avg_Purchases  = round(mean(Purchase_Freq), 1),
    .groups = "drop"
  )
print(summary_table)

cat("\nDone! All 3 visualizations have been printed to the RStudio plot panel.\n")







