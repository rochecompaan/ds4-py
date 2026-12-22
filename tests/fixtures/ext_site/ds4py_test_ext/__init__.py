from ds4py._native.bindings import Binding

BINDINGS = (
    Binding(
        "ds4_engine_layer_compress_ratio",
        "uint32_t ds4_engine_layer_compress_ratio(ds4_engine *e, uint32_t layer)",
    ),
    Binding(
        "ds4_engine_sampling_defaults",
        "void ds4_engine_sampling_defaults(ds4_engine *e, float *temperature, int *top_k, float *top_p, float *min_p)",
        required=False,
    ),
)
