/* Minimal tensor-parallel boundary double: records the transport close order. */
#include "ds4_tp.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct ds4_session {
    void *unused;
};

enum { OP_CREATE = 1, OP_BIND = 2, OP_SEND_STOP = 3, OP_FREE = 4, OP_ENGINE_CLOSE = 5, OP_SESSION_FREE = 6 };
static int order[16];
static int order_n = 0;
static void record(int op) { if (order_n < 16) order[order_n++] = op; }
int tp_stub_order(int i) { return i < order_n ? order[i] : -1; }

int ds4_engine_open(ds4_engine **out, const ds4_engine_options *opt) {
    (void)opt;
    *out = (ds4_engine *)(uintptr_t)0x1234;
    return 0;
}
void ds4_engine_close(ds4_engine *e) { (void)e; record(OP_ENGINE_CLOSE); }
const char *ds4_engine_model_name(ds4_engine *e) { (void)e; return "tp-stub"; }
int ds4_engine_model_id(ds4_engine *e) { (void)e; return 10; }
bool ds4_engine_is_deepseek41(ds4_engine *e) { (void)e; return false; }
bool ds4_engine_is_glm_dsa(ds4_engine *e) { (void)e; return false; }
bool ds4_engine_is_qwen4(ds4_engine *e) { (void)e; return false; }
bool ds4_engine_has_vision(ds4_engine *e) { (void)e; return false; }
int ds4_engine_routed_quant_bits(ds4_engine *e) { (void)e; return 8; }
int ds4_engine_mtp_draft_tokens(ds4_engine *e) { (void)e; return 1; }
int ds4_engine_vocab_size(ds4_engine *e) { (void)e; return 256; }
uint64_t ds4_engine_model_bytes(ds4_engine *e) { (void)e; return 7; }
int ds4_engine_layer_count(ds4_engine *e) { (void)e; return 6; }
int ds4_engine_embd_dim(ds4_engine *e) { (void)e; return 64; }
void ds4_engine_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step,
                                 uint32_t *per_token, uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e;
    *start = 0;
    *step = 1;
    *per_token = 2;
    memset(mask, 0, sizeof(uint64_t) * DS4_TP_GATE_MASK_WORDS);
}
int ds4_tp_create(ds4_tp **out, const ds4_tp_options *opt, const ds4_tp_identity *id,
                  char *err, size_t errlen) {
    (void)opt; (void)id; (void)err; (void)errlen;
    /* DS4_TP_STUB_BLOCK_CREATE simulates a leader accept() with no worker:
     * the native call never returns, matching upstream's unbounded accept. */
    if (getenv("DS4_TP_STUB_BLOCK_CREATE")) {
        for (;;) usleep(10000);
    }
    *out = (ds4_tp *)(uintptr_t)0x5555;
    record(OP_CREATE);
    return 1;
}
int ds4_engine_tp_bind(ds4_engine *e, ds4_tp *tp, char *err, size_t errlen) {
    (void)e; (void)tp; (void)err; (void)errlen;
    record(OP_BIND);
    return 1;
}
int ds4_tp_send_stop(ds4_tp *tp) { (void)tp; record(OP_SEND_STOP); return 1; }
void ds4_tp_free(ds4_tp *tp) { (void)tp; record(OP_FREE); }
int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx) {
    (void)e; (void)ctx;
    *out = calloc(1, sizeof(**out));
    return 0;
}
void ds4_session_free(ds4_session *s) { free(s); record(OP_SESSION_FREE); }

/* Worker loop double: blocks until a stop-file named by DS4_TP_STUB_STOP appears,
 * then returns 0. Records the loop entry so the test can observe the engine was
 * opened before the blocking worker loop ran. */
int tp_stub_worker_started(void);
static int worker_started = 0;
int tp_stub_worker_started(void) { return worker_started; }
int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt) {
    (void)engine; (void)opt;
    worker_started = 1;
    const char *stop_path = getenv("DS4_TP_STUB_STOP");
    while (stop_path == NULL || access(stop_path, F_OK) != 0) {
        usleep(10000);
    }
    return 0;
}
