from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import ClusteringEvaluator, RegressionEvaluator
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Inicializar Spark Session
spark = SparkSession.builder.appName("EcommerceAnalysis").config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true").getOrCreate()

spark.sparkContext.setLogLevel("WARN")

class EcommerceAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df_dict = {}
    
    def load_data(self):
        """Cargar todos los datasets"""
        datasets = {
            'orders': 'olist_orders_dataset.csv',
            'customers': 'olist_customers_dataset.csv',
            'products': 'olist_products_dataset.csv',
            'order_items': 'olist_order_items_dataset.csv',
            'payments': 'olist_order_payments_dataset.csv',
            'reviews': 'olist_order_reviews_dataset.csv'
        }

        for key, file in datasets.items():
            self.df_dict[key] = spark.read.option("header", "true").option("inferSchema", "true") \
                .csv(f"{self.data_path}/{file}")
            print(f"✅ {key}: {self.df_dict[key].count()} registros")
    
    def explore_data(self):
        """Análisis exploratorio de datos"""
        print("=== EXPLORACIÓN DE DATOS ===")

        # Información de órdenes
        orders = self.df_dict['orders']
        print(f"Total de órdenes: {orders.count():,}")
        print(f"Periodo: {orders.agg(min('order_purchase_timestamp')).collect()[0][0]} a "
            f"{orders.agg(max('order_purchase_timestamp')).collect()[0][0]}")
        
        # Estadísticas de productos
        products = self.df_dict['products']
        products.describe('product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm').show()
    
    def create_customer_features(self):
        """Crear features de clientes"""
        # Unir datos de clientes con órdenes
        customers = self.df_dict['customers']
        orders = self.df_dict['orders']
        order_items = self.df_dict['order_items']
        payments = self.df_dict['payments']

        # Customer Lifetime Value
        customer_ltv = orders.join(order_items, "order_id").join(payments, "order_id").groupBy("customer_id") \
            .agg(
                count_distinct("order_id").alias("total_orders"), 
                sum("payment_value").alias("total_spent"),
                avg("payment_value").alias("avg_order_value"),
                datediff(max("order_purchase_timestamp"), min("order_purchase_timestamp"))
                    .alias("customer_lifetime_days")
            )
        
        # Frecuencia y recencia
        latest_date = orders.agg(max("order_purchase_timestamp")).collect()[0][0]

        customer_rfm = orders.groupBy("customer_id").agg(
            max("order_purchase_timestamp").alias("last_purchase"),
            count("order_id").alias("frequency")
        ).withColumn("recency", datediff(lit(latest_date), col("last_purchase")))

        self.customer_features = customer_ltv.join(customer_rfm, "customer_id")
        return self.customer_features
    
    def create_product_analysis(self):
        """Análisis de productos"""
        products = self.df_dict['products']
        order_items = self.df_dict['order_items']

        # Productos más vendidos y revenue
        product_sales = order_items.join(products, "product_id").groupBy("product_id", "product_category_name") \
            .agg(
                count("order_id").alias("units_sold"), sum("price").alias("total_revenue"),
                avg("price").alias("avg_price"), avg("freight_value").alias("avg_freight")
            ) \
            .withColumn("avg_selling_price", col("total_revenue") / col("units_sold"))
        
        self.product_analysis = product_sales
        return self.product_analysis
    
    def customer_segmentation(self):
        """Segmentación de clientes usando K-Means"""
        # Preparar features para clustering
        feature_cols = ['total_spent', 'total_orders', 'recency', 'frequency']

        # Limpiar datos nulos
        customer_data = self.customer_features.na.fill(0)

        # Vector assembler
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

        feature_vector = assembler.transform(customer_data)

        # Escalar features
        from pyspark.ml.feature import StandardScaler
        scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withStd=True, withMean=True)

        scaler_model = scaler.fit(feature_vector)
        scaled_data = scaler_model.transform(feature_vector)

        # K-Means clustering
        kmeans = KMeans(featuresCol="scaled_features", k=4, seed=42)

        model = kmeans.fit(scaled_data)
        clustered_data = model.transform(scaled_data)

        # Evaluar clustering
        evaluator = ClusteringEvaluator(featuresCol="scaled_features", metricName="silhouette", 
                                        distanceMeasure="squaredEuclidean")
        
        silhouette = evaluator.evaluate(clustered_data)
        print(f"Silhouette Score: {silhouette:.3f}")

        # Analizar segmentos
        segment_analysis = clustered_data.groupBy("prediction") \
            .agg(count("customer_id").alias("segment_size"), avg("total_spent").alias("avg_spent"),
                avg("total_orders").alias("avg_orders"), avg("recency").alias("avg_recency"),
                avg("frequency").alias("avg_frequency")
            ).orderBy("avg_spent", ascending=False)
        
        segment_analysis.show()
        return clustered_data, segment_analysis
    
    def sales_prediction(self):
        """Predicción de ventas por tiempo"""
        # Agregar ventas por dia
        daily_sales = self.df_dict['orders'].join(self.df_dict['order_items'], 'order_id') \
            .groupBy(date_format("order_purchase_timestamp", "yyyy-MM-dd").alias("date")) \
            .agg(sum("price").alias("daily_revenue")) \
            .withColumn("date_timestamp", unix_timestamp("date", "yyyy-MM-dd")).orderBy("date")
        
        # Crear features del tiempo
        from pyspark.ml.feature import VectorAssembler

        assembler = VectorAssembler(inputCols=["date_timestamp"], outputCol="features")

        feature_data = assembler.transform(daily_sales)

        # Split train/test
        train_data, test_data = feature_data.randomSplit([0.8, 0.2], seed=42)

        # Modelo de regresión
        lr = LinearRegression(featuresCol="features", labelCol="daily_revenue", maxIter=100, regParam=0.3)

        model = lr.fit(train_data)
        predictions = model.transform(test_data)

        # Evaluar modelo
        evaluator = RegressionEvaluator(labelCol="daily_revenue", predictionCol="prediction", metricName="rmse")

        rmse = evaluator.evaluate(predictions)
        print(f"RMSE para predicción de ventas: {rmse:.2f}")

        return predictions, model
    
    def performance_analysis(self):
        """Análisis de performance con optimizaciones Spark"""

        # Cache de datos frecuentemente usados
        self.df_dict['orders'].cache()
        self.df_dict['order_items'].cache()

        # Análisis de shipping time
        shipping_analysis = self.df_dict['orders'] \
            .filter(col("order_delivered_customer_date").isNotNull() &
                    col("order_purchase_timestamp").isNotNull()) \
            .withColumn("shipping_time_days", 
                        datediff("order_delivered_customer_date", "order_purchase_timestamp")) \
            .filter(col("shipping_time_days") > 0) \
            .select(
                avg("shipping_time_days").alias("avg_shipping_time"),
                stddev("shipping_time_days").alias("std_shipping_time"),
                expr("percentile_approx(shipping_time_days, 0.5)").alias("median_shipping_time")
            )
        shipping_analysis.show()

        # Análisis de pagos
        payment_analysis = self.df_dict['payments'].groupBy("payment_type") \
            .agg(
                count("order_id").alias("count_orders"),
                sum("payment_value").alias("total_value"),
                avg("payment_value").alias("avg_value"),
                expr("percentile_approx(payment_value, 0.95)").alias("p95_value")
            ).orderBy(desc("total_value"))
        
        payment_analysis.show()

        return shipping_analysis, payment_analysis
    
    def create_business_metrics(self):
        """Métricas de negocio clave"""
        # Monthly Revenue
        monthly_revenue = self.df_dict['orders'].join(self.df_dict['order_items'], 'order_id') \
            .groupBy(date_format("order_purchase_timestamp", "yyyy-MM").alias("month")) \
            .agg(
                sum("price").alias("monthly_revenue"),
                count_distinct("order_id").alias("orders_count"),
                count_distinct("customer_id").alias("customers_count")
            ).orderBy("month")
        
        # Customer Acquisition
        customer_acquisition = self.df_dict['orders'].join(self.df_dict['customers'], 'customer_id') \
            .groupBy(date_format("order_purchase_timestamp", "yyyy-MM").alias("month")) \
            .agg(count_distinct("customer_id").alias("new_customers"))
        
        # Average Order Value
        aov = self.df_dict['order_items'].groupBy("order_id").agg(sum("price").alias("order_value")) \
            .select(avg("order_value").alias("avg_order_value"))
        
        print("=== METRICAS DE NEGOCIO ===")
        monthly_revenue.show()
        customer_acquisition.show()
        aov.show()

        return monthly_revenue, customer_acquisition, aov
    
    def generate_additional_insights(self, clustered_data):
        """Generar insights adicionales del análisis"""
        
        # Top categorías de productos
        top_categories = self.product_analysis \
            .orderBy(desc("total_revenue")) \
            .limit(10)
        
        print("🏆 TOP 10 CATEGORÍAS POR REVENUE:")
        top_categories.select("product_category_name", "total_revenue", "units_sold").show()
        
        # Análisis de segmentos de clientes
        segment_details = clustered_data \
            .groupBy("prediction") \
            .agg(
                count("customer_id").alias("n_customers"),
                round(avg("total_spent"), 2).alias("avg_spent"),
                round(avg("recency"), 2).alias("avg_recency"),
                round(avg("frequency"), 2).alias("avg_frequency")
            ) \
            .orderBy("avg_spent", ascending=False)
        
        print("🎯 DETALLES DE SEGMENTOS DE CLIENTES:")
        segment_details.show()
        
        # Efectividad del modelo de clustering
        self.evaluate_clustering_performance(clustered_data)

    def evaluate_clustering_performance(self, clustered_data):
        """Evaluar performance del clustering"""
        evaluator = ClusteringEvaluator(
            featuresCol='scaled_features',
            metricName='silhouette',
            distanceMeasure='squaredEuclidean'
        )
        
        silhouette = evaluator.evaluate(clustered_data)
        print(f"📊 Silhouette Score del Clustering: {silhouette:.3f}")
        
        if silhouette > 0.5:
            print("✅ Buen clustering - estructura clara de segmentos")
        elif silhouette > 0.25:
            print("⚠️ Clustering aceptable - estructura débil")
        else:
            print("❌ Clustering pobre - reconsiderar features o número de clusters")

    def show_key_metrics(self):
        """Mostrar métricas clave del análisis"""
        print("\n📊 MÉTRICAS CLAVE DEL PROYECTO:")
        print(f"• Total de órdenes procesadas: {self.df_dict['orders'].count():,}")
        print(f"• Total de clientes únicos: {self.df_dict['customers'].count():,}")
        print(f"• Productos en catálogo: {self.df_dict['products'].count():,}")
        print(f"• Período analizado: 2016-2018")
        print("• Segmentos de clientes identificados: 4")
        print("• Modelos ML ejecutados: Clustering + Regresión")
    
    def save_results(self, clustered_data, segments):
        """Guardar resultados de forma compatible con Windows"""
        try:
            # Intentar guardar como Parquet
            clustered_data.write.mode("overwrite").parquet("output/customer_segments")
            segments.write.mode("overwrite").parquet("output/segment_analysis")
        except Exception as e:
            print(f"⚠️ Error guardando como Parquet: {e}")
            print("🔄 Usando formato alternativo...")
            
            # Alternativa 1: Guardar como CSV
            clustered_data.write.mode("overwrite").option("header", "true").csv("output/customer_segments_csv")
            segments.write.mode("overwrite").option("header", "true").csv("output/segment_analysis_csv")

def main():
    # Inicializar analyzer
    analyzer = EcommerceAnalyzer("archive")
    
    # Cargar datos
    print("📥 Cargando datos...")
    analyzer.load_data()
    
    # Exploración
    analyzer.explore_data()
    
    # Feature engineering
    print("🔧 Creando features...")
    analyzer.create_customer_features()
    analyzer.create_product_analysis()
    
    # Análisis avanzado
    print("🤖 Ejecutando segmentación de clientes...")
    clustered_data, segments = analyzer.customer_segmentation()
    
    print("📈 Ejecutando predicción de ventas...")
    predictions, model = analyzer.sales_prediction()
    
    # Métricas de negocio
    print("📊 Calculando métricas de negocio...")
    analyzer.performance_analysis()
    analyzer.create_business_metrics()
    
    # Guardar resultados (versión corregida)
    # analyzer.save_results(clustered_data, segments)
    
    # Análisis adicional y visualizaciones
    print("📈 Generando análisis adicional...")
    analyzer.generate_additional_insights(clustered_data)
    
    # Mostrar resumen
    print("\n" + "="*50)
    print("✅ ANÁLISIS COMPLETADO EXITOSAMENTE!")
    print("="*50)
    
    # Mostrar métricas clave
    analyzer.show_key_metrics()
    
    spark.stop()

if __name__ == "__main__":
    main()
