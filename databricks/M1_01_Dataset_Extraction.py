# Databricks notebook source
# MAGIC %sh
# MAGIC df -h /tmp

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC mkdir -p /tmp/ecommerce_clickstream
# MAGIC
# MAGIC unzip -o \
# MAGIC   /Volumes/ecommerce_intelligence/bronze/raw_data/ecommerce-clickstream.zip \
# MAGIC   -d /tmp/ecommerce_clickstream

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC ls -lh /tmp/ecommerce_clickstream/
# MAGIC
# MAGIC du -h /tmp/ecommerce_clickstream/2019-Oct.csv

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC mkdir -p /tmp/ecommerce_clickstream
# MAGIC
# MAGIC unzip -o \
# MAGIC   /Volumes/ecommerce_intelligence/bronze/raw_data/ecommerce-clickstream.zip \
# MAGIC   -d /tmp/ecommerce_clickstream
# MAGIC
# MAGIC echo "----------------------------------------"
# MAGIC echo "Extracted file:"
# MAGIC ls -lh /tmp/ecommerce_clickstream/2019-Oct.csv
# MAGIC
# MAGIC echo "----------------------------------------"
# MAGIC echo "Moving CSV to Bronze Volume..."
# MAGIC
# MAGIC cp \
# MAGIC   /tmp/ecommerce_clickstream/2019-Oct.csv \
# MAGIC   /Volumes/ecommerce_intelligence/bronze/raw_data/2019-Oct.csv
# MAGIC
# MAGIC echo "----------------------------------------"
# MAGIC echo "File in Bronze Volume:"
# MAGIC ls -lh /Volumes/ecommerce_intelligence/bronze/raw_data/2019-Oct.csv

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC echo "=== Files in Bronze Volume ==="
# MAGIC ls -lh /Volumes/ecommerce_intelligence/bronze/raw_data/
# MAGIC
# MAGIC echo ""
# MAGIC echo "=== CSV Header ==="
# MAGIC head -n 1 /Volumes/ecommerce_intelligence/bronze/raw_data/2019-Oct.csv
# MAGIC
# MAGIC echo ""
# MAGIC echo "=== First 3 Rows ==="
# MAGIC head -n 4 /Volumes/ecommerce_intelligence/bronze/raw_data/2019-Oct.csv

# COMMAND ----------

## deleting the zip from data bricks

%sh
rm /Volumes/ecommerce_intelligence/bronze/raw_data/ecommerce-clickstream.zip

echo "Remaining files:"
ls -lh /Volumes/ecommerce_intelligence/bronze/raw_data/

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

