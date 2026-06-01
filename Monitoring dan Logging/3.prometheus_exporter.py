from prometheus_client import Counter, Histogram, Gauge

# METRIK API & INFERENCE
REQUEST_COUNT = Counter('model_request_total', 'Total inference requests', ['endpoint'])
SUCCESS_COUNT = Counter('model_request_success_total', 'Total successful inferences')
ERROR_COUNT = Counter('model_request_error_total', 'Total failed inferences', ['error_type'])
LATENCY = Histogram('model_inference_latency_seconds', 'Time taken for inference')
BATCH_SIZE = Histogram('model_request_batch_size', 'Number of instances per request')

# METRIK SISTEM
CPU_USAGE = Gauge('system_cpu_usage_percent', 'CPU usage percentage')
RAM_USAGE = Gauge('system_ram_usage_bytes', 'RAM usage in bytes')

# METRIK DATA & BISNIS (Mendeteksi Data Drift)
PREDICTION_VALUE = Histogram(
    'model_prediction_value_rupiah', 
    'Distribution of predicted house prices',
    buckets=[5e8, 1e9, 2e9, 5e9, 1e10, 2e10] # Bucket dari 500jt hingga 20 Miliar
)
INPUT_BEDROOMS = Histogram('input_bedrooms_count', 'Distribution of input bedrooms', buckets=[1, 2, 3, 4, 5, 10])
INPUT_BUILDING_SIZE = Histogram('input_building_size_m2', 'Distribution of input building size', buckets=[36, 45, 60, 100, 200, 500])