/* Small ABI boundary double: never loads a model or runs inference. */
#include "ds4.h"
#include "ds4_tp.h"
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <errno.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

struct ds4_session {
    ds4_tokens tokens;
    ds4_session_progress_fn progress, display;
    ds4_session_cancel_fn cancel;
    float logits[256];
    int logits_set;
    pthread_t owner;
};
static int frees, clears, snapshots, wrong_thread_frees, fail_snapshot;
static int copy_logits_result = 256;
static int tp_peer_fd = -1;
static int tp_mirror_failed = 0;

/* Leader-side mirror of one session sync over the TP stub socket. Returns 0 on
 * success, nonzero when the peer is gone (EOF/EPIPE). */
static int tp_mirror_sync(void) {
    if (tp_peer_fd < 0) return 0;
    char byte = 'S';
    ssize_t w = send(tp_peer_fd, &byte, 1, MSG_NOSIGNAL);
    if (w != 1) return 1;
    char ack;
    ssize_t r = read(tp_peer_fd, &ack, 1);
    return r == 1 ? 0 : 1;
}
void stub_copy_logits_result(int result) { copy_logits_result = result; }
int stub_wrong_thread_frees(void) { return wrong_thread_frees; }
void stub_fail_snapshot(int fail) { fail_snapshot = fail; }
int stub_frees(void) { return frees; }
int stub_clears(void) { return clears; }
int stub_snapshots(void) { return snapshots; }
int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx) {
    if (e != (ds4_engine *)(uintptr_t)0x1234 || ctx != 64) return 1;
    *out = calloc(1, sizeof(**out));
    (*out)->owner = pthread_self();
    return 0;
}
void ds4_session_free(ds4_session *s) {
    if (!pthread_equal(s->owner, pthread_self())) wrong_thread_frees++;
    free(s->tokens.v); free(s); frees++;
}
void ds4_engine_close(ds4_engine *e) { (void)e; fprintf(stderr, "DS4_TP_STUB_ENGINE_CLOSED\n"); }
void ds4_session_set_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud) {
    (void)ud; s->progress = fn; if (!fn) clears++;
}
void ds4_session_set_display_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud) {
    (void)ud; s->display = fn; if (!fn) clears++;
}
void ds4_session_set_cancel(ds4_session *s, ds4_session_cancel_fn fn, void *ud) {
    (void)ud; s->cancel = fn; if (!fn) clears++;
}
int ds4_session_sync(ds4_session *s, const ds4_tokens *t, char *err, size_t n) {
    if (!t->len) { snprintf(err, n, "empty prompt"); return 1; }
    if (s->display) s->display(NULL, "prefill_display", 0, t->len);
    if (s->progress) s->progress(NULL, "prefill_chunk", t->len, t->len);
    if (s->cancel && s->cancel(NULL)) return 2;
    if (tp_peer_fd >= 0 && tp_mirror_sync()) {
        tp_mirror_failed = 1;
        snprintf(err, n, "tp peer closed");
        return 1;
    }
    free(s->tokens.v);
    s->tokens.v = malloc(t->len * sizeof(int));
    memcpy(s->tokens.v, t->v, t->len * sizeof(int)); s->tokens.len = t->len;
    return 0;
}
const ds4_tokens *ds4_session_tokens(ds4_session *s) { return &s->tokens; }
int ds4_session_copy_logits(ds4_session *s, float *out, int cap) {
    if (cap != 256) return -1;
    if (!s->logits_set) for (int i = 0; i < 256; i++) s->logits[i] = (float)i;
    memcpy(out, s->logits, sizeof(s->logits));
    return copy_logits_result;
}
int ds4_session_set_logits(ds4_session *s, const float *logits, int n) {
    if (n != 256) return 1;
    memcpy(s->logits, logits, sizeof(s->logits)); s->logits_set = 1;
    return 0;
}
int ds4_session_eval(ds4_session *s, int token, char *err, size_t n) {
    (void)s; (void)token; snprintf(err, n, "eval rejected"); return 1;
}
static int speculative_status = 3;
static char speculative_call[256];
void stub_speculative_status(int status) { speculative_status = status; }
const char *stub_speculative_call(void) { return speculative_call; }
int ds4_session_eval_speculative(ds4_session *s, int first_token,
        int max_tokens, int eos_token, float temperature, int top_k,
        float top_p, float min_p, uint64_t *rng, int *accepted,
        int accepted_cap, char *err, size_t errlen) {
    (void)s;
    snprintf(speculative_call, sizeof(speculative_call),
             "%d,%d,%d,%.2f,%d,%.2f,%.2f,%llu,%d", first_token, max_tokens,
             eos_token, temperature, top_k, top_p, min_p,
             (unsigned long long)*rng, accepted_cap);
    if (speculative_status < 0) {
        snprintf(err, errlen, "speculative rejected");
        return speculative_status;
    }
    for (int i = 0; i < speculative_status; i++) accepted[i] = first_token + i;
    return speculative_status;
}
int ds4_session_save_snapshot(ds4_session *s, ds4_session_snapshot *snap, char *err, size_t n) {
    (void)s; snap->ptr = malloc(4); snap->cap = 4;
    if (fail_snapshot) { snprintf(err, n, "snapshot write rejected"); return 1; }
    snap->len = 4; return 0;
}
int ds4_session_load_snapshot(ds4_session *s, const ds4_session_snapshot *snap, char *err, size_t n) {
    (void)s; (void)snap; (void)err; (void)n; return 0;
}
void ds4_session_snapshot_free(ds4_session_snapshot *snap) {
    if (snap->ptr) snapshots++;
    free(snap->ptr); memset(snap, 0, sizeof(*snap));
}
int ds4_session_sample(ds4_session *s, float t, int k, float p, float m, uint64_t *rng) {
    (void)s; if (t != 0.5f || k != 7 || p != 0.75f || m != 0.25f) return -1;
    *rng += 8; return 42;
}
void ds4_tokenize_text(ds4_engine *e, const char *text, ds4_tokens *out) {
    (void)e; (void)text; out->v = malloc(2*sizeof(int)); out->v[0]=7; out->v[1]=9; out->len=out->cap=2;
}
void ds4_tokens_free(ds4_tokens *t) { free(t->v); memset(t, 0, sizeof(*t)); }
char *ds4_token_text(ds4_engine *e, int token, size_t *len) {
    (void)e; (void)token; char *p=malloc(3); memcpy(p,"a\0b",3); *len=3; return p;
}
static char opened_lock[1024];
const char *stub_opened_lock(void) { return opened_lock; }
int ds4_engine_open(ds4_engine **out, const ds4_engine_options *opt) {
    snprintf(opened_lock, sizeof(opened_lock), "%s", getenv("DS4_LOCK_FILE"));
    if (opt->context_size == 13) return 1;
    *out = (ds4_engine *)(uintptr_t)0x1234;
    return 0;
}
static int info_reads;
int stub_info_reads(void) { return info_reads; }
const char *ds4_engine_model_name(ds4_engine *e) { (void)e; info_reads++; return "stub-model"; }
int ds4_engine_model_id(ds4_engine *e) { (void)e; return 17; }
bool ds4_engine_is_deepseek41(ds4_engine *e) { (void)e; return false; }
bool ds4_engine_is_glm_dsa(ds4_engine *e) { (void)e; return true; }
bool ds4_engine_is_qwen4(ds4_engine *e) {
    (void)e;
#ifdef STUB_MELLUM
    return true;
#else
    return false;
#endif
}
#ifdef STUB_MELLUM
bool ds4_engine_is_mellum(ds4_engine *e) { (void)e; return true; }
#endif
#ifdef STUB_QWEN4
bool ds4_engine_is_qwen4_35b(ds4_engine *e) { (void)e; return true; }
bool ds4_engine_mtp_exact_sampling(ds4_engine *e) { (void)e; return true; }
#endif
#ifdef STUB_MISTRAL5
bool ds4_engine_is_mistral5(ds4_engine *e) { (void)e; return true; }
const char *ds4_engine_mistral5_model_id(ds4_engine *e) { (void)e; return "mistral-5-nano"; }
#endif
#ifdef STUB_HAS_VISION
bool ds4_engine_has_vision(ds4_engine *e) { (void)e; return true; }
#else
bool ds4_engine_has_vision(ds4_engine *e) { (void)e; return false; }
#endif
int ds4_engine_routed_quant_bits(ds4_engine *e) { (void)e; return 4; }
int ds4_engine_mtp_draft_tokens(ds4_engine *e) {
    (void)e;
#ifdef STUB_MISTRAL5
    return 2;
#else
    return 1;
#endif
}
int ds4_engine_vocab_size(ds4_engine *e) { (void)e; return 256; }
static unsigned char staged_payload[4096];
static size_t staged_size;
static int payload_frees, payload_writes, payload_loads;
static int fail_stage, fail_write, fail_load;
void stub_fail_payload(int stage, int write, int load) {
    fail_stage = stage; fail_write = write; fail_load = load;
}
int stub_payload_frees(void) { return payload_frees; }
int stub_payload_writes(void) { return payload_writes; }
int stub_payload_loads(void) { return payload_loads; }
uint64_t ds4_session_payload_bytes(ds4_session *s) {
    return 4u + 4u * (uint64_t)s->tokens.len;
}
int ds4_session_stage_payload(ds4_session *s, ds4_session_payload_file *out, char *err, size_t n) {
    size_t size = 4u + 4u * (size_t)s->tokens.len;
    if (fail_stage) { snprintf(err, n, "stage rejected: checkpoint is invalid"); return 1; }
    if (size > sizeof(staged_payload)) { snprintf(err, n, "stage rejected: payload too large"); return 1; }
    memcpy(staged_payload, &s->tokens.len, 4);
    memcpy(staged_payload + 4, s->tokens.v, size - 4);
    staged_size = size;
    out->path = strdup("stub-payload.bin");
    out->bytes = size;
    return 0;
}
int ds4_session_write_staged_payload(const ds4_session_payload_file *payload,
                                     FILE *fp, char *err, size_t n) {
    if (fail_write) { snprintf(err, n, "write rejected: disk full"); return 1; }
    if (!payload->path || payload->bytes != staged_size) {
        snprintf(err, n, "write rejected: unknown staged payload"); return 1;
    }
    if (fwrite(staged_payload, 1, staged_size, fp) != staged_size) {
        snprintf(err, n, "write rejected: short write"); return 1;
    }
    payload_writes++;
    return 0;
}
void ds4_session_payload_file_free(ds4_session_payload_file *payload) {
    payload_frees++;
    free(payload->path); memset(payload, 0, sizeof(*payload));
}
int ds4_session_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                             char *err, size_t n) {
    unsigned char buffer[4096];
    int count;
    if (fail_load) { snprintf(err, n, "load rejected: corrupt payload"); return 1; }
    if (payload_bytes < 4 || payload_bytes % 4 || payload_bytes > sizeof(buffer)) {
        snprintf(err, n, "load rejected: bad payload size"); return 1;
    }
    if (fread(buffer, 1, (size_t)payload_bytes, fp) != payload_bytes) {
        snprintf(err, n, "load rejected: truncated payload"); return 1;
    }
    memcpy(&count, buffer, 4);
    if (count < 0 || 4u + 4u * (size_t)count != payload_bytes) {
        snprintf(err, n, "load rejected: token count mismatch"); return 1;
    }
    free(s->tokens.v);
    s->tokens.v = malloc(4u * (size_t)count);
    memcpy(s->tokens.v, buffer + 4, 4u * (size_t)count);
    s->tokens.len = s->tokens.cap = count;
    payload_loads++;
    return 0;
}

/* ---- Vision boundary double ---- */
static int vision_allocs, vision_frees;
static int fail_encode, empty_encode;
static int nonfinite_encode;  /* 0 = finite, 1 = NaN, 2 = +Inf */
static int fail_append_image = -1;
static int empty_append;
static int sync_multimodal_calls;
#define STUB_EMBD_DIM 2

void ds4_tokens_push(ds4_tokens *tv, int token) {
    if (tv->cap <= tv->len) {
        int newcap = tv->cap ? tv->cap * 2 : 16;
        tv->v = realloc(tv->v, (size_t)newcap * sizeof(int));
        tv->cap = newcap;
    }
    tv->v[tv->len++] = token;
}

void stub_fail_encode(int fail, int empty) { fail_encode = fail; empty_encode = empty; }
void stub_nonfinite_encode(int mode) { nonfinite_encode = mode; }
void stub_fail_append_image(int index) { fail_append_image = index; }
void stub_empty_append(int empty) { empty_append = empty; }
int stub_vision_allocs(void) { return vision_allocs; }
int stub_vision_frees(void) { return vision_frees; }
int stub_vision_live(void) { return vision_allocs - vision_frees; }
int stub_sync_multimodal_calls(void) { return sync_multimodal_calls; }

#ifndef STUB_HIDE_EMBD_DIM
int ds4_engine_embd_dim(ds4_engine *e) { (void)e; return STUB_EMBD_DIM; }
#endif

static int stub_fill_embedding(ds4_vision_embedding *out) {
    if (fail_encode) return 0;
    memset(out, 0, sizeof(*out));
    if (empty_encode) return 1;  /* Success with a non-finite/empty result. */
    out->token_count = 4;
    size_t count = (size_t)out->token_count * STUB_EMBD_DIM;
    out->data = malloc(count * sizeof(float));
    for (size_t i = 0; i < count; i++) {
        if (nonfinite_encode == 1) out->data[i] = NAN;
        else if (nonfinite_encode == 2) out->data[i] = INFINITY;
        else out->data[i] = (float)(i + 1);
    }
    for (int i = 0; i < 32; i++) out->fingerprint[i] = (uint8_t)(vision_allocs + i);
    vision_allocs++;
    return 1;
}

int ds4_engine_vision_encode_memory(ds4_engine *e, const uint8_t *encoded,
                                    size_t encoded_len, ds4_vision_embedding *out,
                                    char *error, size_t error_cap) {
    (void)e; (void)encoded; (void)encoded_len;
    if (!stub_fill_embedding(out)) { snprintf(error, error_cap, "encode rejected"); return 0; }
    return 1;
}

int ds4_engine_vision_encode_file(ds4_engine *e, const char *path,
                                  ds4_vision_embedding *out, char *error, size_t error_cap) {
    (void)e; (void)path;
    if (!stub_fill_embedding(out)) { snprintf(error, error_cap, "encode rejected"); return 0; }
    return 1;
}

void ds4_vision_embedding_free(ds4_vision_embedding *embedding) {
    if (!embedding) return;
    if (embedding->data) { free(embedding->data); vision_frees++; }
    memset(embedding, 0, sizeof(*embedding));
}

#ifndef STUB_HIDE_APPEND
int ds4_chat_append_multimodal_message(ds4_engine *e, ds4_tokens *tokens,
        const char *role, const char *const *text_parts,
        ds4_vision_embedding *embeddings, size_t image_count,
        ds4_vision_span *spans, char *error, size_t error_cap) {
    (void)e; (void)role; (void)text_parts;
    if (image_count == 0) return 1;
    if (empty_append) return 1;  /* Success with no appended tokens: empty delta. */
    int old_len = tokens->len;
    size_t moved = 0;
    for (size_t i = 0; i < image_count; i++) {
        if ((int)i == fail_append_image) {
            for (size_t j = 0; j < moved; j++) {
                embeddings[j] = spans[j].embedding;
                memset(&spans[j], 0, sizeof(spans[j]));
            }
            tokens->len = old_len;
            snprintf(error, error_cap, "append rejected at image %zu", i);
            return 0;
        }
        if (!embeddings[i].data || embeddings[i].token_count == 0) {
            for (size_t j = 0; j < moved; j++) {
                embeddings[j] = spans[j].embedding;
                memset(&spans[j], 0, sizeof(spans[j]));
            }
            tokens->len = old_len;
            snprintf(error, error_cap, "invalid image embedding");
            return 0;
        }
        memset(&spans[i], 0, sizeof(spans[i]));
        spans[i].token_start = (uint32_t)tokens->len;
        spans[i].embedding = embeddings[i];
        memset(&embeddings[i], 0, sizeof(embeddings[i]));
        for (uint32_t k = 0; k < spans[i].embedding.token_count; k++) {
            ds4_tokens_push(tokens, 999);
        }
        moved++;
    }
    return 1;
}
#endif

#ifndef STUB_HIDE_SYNC_MM
int ds4_session_sync_multimodal(ds4_session *s, const ds4_tokens *prompt,
                                const ds4_vision_span *images, size_t image_count,
                                char *err, size_t errlen) {
    (void)images; (void)image_count;
    sync_multimodal_calls++;
    return ds4_session_sync(s, prompt, err, errlen);
}
#endif

#ifndef STUB_HIDE_HAS_VISION_STATE
bool ds4_session_has_vision_state(const ds4_session *s) {
    (void)s; return sync_multimodal_calls != 0;
}
#endif


/* ---- Tensor-parallel boundary additions (full stub for subprocess gates) ---- */
uint64_t ds4_engine_model_bytes(ds4_engine *e) { (void)e; return 7; }
int ds4_engine_layer_count(ds4_engine *e) { (void)e; return 6; }
void ds4_engine_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step,
                                 uint32_t *per_token, uint64_t mask[DS4_TP_GATE_MASK_WORDS]) {
    (void)e; *start = 0; *step = 1; *per_token = 2;
    memset(mask, 0, sizeof(uint64_t) * DS4_TP_GATE_MASK_WORDS);
}

static uint16_t tp_stub_port(void) {
    const char *p = getenv("DS4_TP_STUB_PORT");
    return p ? (uint16_t)atoi(p) : 17099;
}

static int tp_stub_connect(int role) {
    /* role 0 = leader (listen/accept), 1 = worker (dial with retry). */
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(tp_stub_port());
    if (role == 0) {
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 2) != 0) return -1;
        int c = accept(fd, NULL, NULL);
        return c;
    }
    for (;;) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) return fd;
        if (errno != ECONNREFUSED && errno != EINTR) return -1;
        usleep(10000);
    }
}

int ds4_tp_create(ds4_tp **out, const ds4_tp_options *opt, const ds4_tp_identity *id,
                  char *err, size_t errlen) {
    (void)id;
    /* DS4_TP_STUB_MISMATCH simulates the hello identity exchange rejecting a
     * mismatched peer, matching ds4_tp_create's failure path. */
    if (getenv("DS4_TP_STUB_MISMATCH")) {
        snprintf(err, errlen, "tp identity mismatch");
        return 0;
    }
    /* DS4_TP_STUB_BLOCK_CREATE simulates a leader accept() with no worker. It
     * uses a real accept() so a signal interrupts the syscall with EINTR and
     * ds4_tp_create returns failure, exactly like the upstream leader. */
    if (getenv("DS4_TP_STUB_BLOCK_CREATE")) {
        fprintf(stderr, "DS4_TP_STUB_CREATE_BLOCKED\n");
        int c = tp_stub_connect(0);
        if (c < 0) {
            snprintf(err, errlen, "tp accept: %s", strerror(errno));
            return 0;
        }
        snprintf(err, errlen, "tp accept: unexpected worker");
        return 0;
    }
    /* DS4_TP_STUB_PORT enables a real connected socket pair for the peer-kill
     * gate: the leader accepts and the worker dials. */
    if (getenv("DS4_TP_STUB_PORT")) {
        int role = (opt->role == DS4_TP_LEADER) ? 0 : 1;
        int c = tp_stub_connect(role);
        if (c < 0) {
            snprintf(err, errlen, "tp connect: %s", strerror(errno));
            return 0;
        }
        tp_peer_fd = c;
        *out = (ds4_tp *)(uintptr_t)0x5555;
        return 1;
    }
    *out = (ds4_tp *)(uintptr_t)0x5555;
    return 1;
}
int ds4_engine_tp_bind(ds4_engine *e, ds4_tp *tp, char *err, size_t errlen) {
    (void)e; (void)tp; (void)err; (void)errlen;
    /* DS4_TP_STUB_BLOCK_BIND keeps a connected leader alive but idle so a
     * peer-kill gate has a deterministic window. */
    if (getenv("DS4_TP_STUB_BLOCK_BIND")) { for (;;) usleep(10000); }
    return 1;
}
int ds4_tp_send_stop(ds4_tp *tp) {
    (void)tp;
    if (tp_peer_fd >= 0) {
        char byte = 'X';
        (void)send(tp_peer_fd, &byte, 1, MSG_NOSIGNAL);
    }
    return 1;
}
void ds4_tp_free(ds4_tp *tp) {
    (void)tp;
    if (tp_peer_fd >= 0) { close(tp_peer_fd); tp_peer_fd = -1; }
}
/* macOS gives a forked child no Metal compiler service, so real engines cannot
 * open there. Reject a worker that runs in a forked copy of this library. */
static int forked_copy = 0;
static void mark_forked_copy(void) { forked_copy = 1; }
__attribute__((constructor)) static void watch_fork(void) { (void)pthread_atfork(NULL, NULL, mark_forked_copy); }

static int tp_worker_started = 0;
int tp_stub_worker_started(void) { return tp_worker_started; }
int tp_stub_mirror_failed(void) { return tp_mirror_failed; }
int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt) {
    (void)engine;
    if (forked_copy) { fprintf(stderr, "worker runs in a forked process\n"); return 1; }
    tp_worker_started = 1;
    if (getenv("DS4_TP_STUB_PORT")) {
        /* Connected pair: read mirrored commands; EOF means the leader died. */
        char cmd;
        for (;;) {
            ssize_t n = read(tp_peer_fd, &cmd, 1);
            if (n == 0) return 1; /* leader closed -> peer failure */
            if (n < 0) { if (errno == EINTR) continue; return 1; }
            if (cmd == 'S') { char ack = 'A'; (void)send(tp_peer_fd, &ack, 1, MSG_NOSIGNAL); }
            else if (cmd == 'X') return 0; /* leader sent STOP */
        }
    }
    (void)opt;
    const char *stop_path = getenv("DS4_TP_STUB_STOP");
    while (stop_path == NULL || access(stop_path, F_OK) != 0) { usleep(10000); }
    return 0;
}

/* Additional v2-profile-required boundaries not covered by api_stub.c. */
bool ds4_engine_is_qwen4_35b(ds4_engine *e) { (void)e; return false; }
bool ds4_engine_mtp_exact_sampling(ds4_engine *e) { (void)e; return false; }
void ds4_apply_qwen4_sampling_defaults(ds4_engine *e, ds4_think_mode mode, ds4_sampling_options *options) {
    (void)e; (void)mode; (void)options;
}
void ds4_session_begin_sampling(ds4_session *s, float presence_penalty) { (void)s; (void)presence_penalty; }
void ds4_session_note_output(ds4_session *s, int token) { (void)s; (void)token; }

/* Remaining required core bindings not covered by api_stub.c (no-op doubles). */
void ds4_tokenize_rendered_chat(ds4_engine *e, const char *text, ds4_tokens *out) {
    (void)e; (void)text; out->v = malloc(2 * sizeof(int)); out->v[0] = 7; out->v[1] = 9; out->len = out->cap = 2;
}
void ds4_chat_begin(ds4_engine *e, ds4_tokens *tokens) { (void)e; (void)tokens; }
void ds4_chat_append_think_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode mode) { (void)e; (void)tokens; (void)mode; }
void ds4_chat_append_message(ds4_engine *e, ds4_tokens *tokens, const char *role, const char *content) {
    (void)e; (void)tokens; (void)role; (void)content;
}
void ds4_chat_append_assistant_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode think_mode) {
    (void)e; (void)tokens; (void)think_mode;
}
const char *ds4_qwen4_reasoning_effort_text(ds4_think_mode mode) { (void)mode; return NULL; }
int ds4_token_eos(ds4_engine *e) { (void)e; return 0; }
bool ds4_token_is_stop(ds4_engine *e, int token) { (void)e; (void)token; return false; }
bool ds4_token_is_stop_for_think_mode(ds4_engine *e, int token, ds4_think_mode mode) {
    (void)e; (void)token; (void)mode; return false;
}
int ds4_session_argmax(ds4_session *s) { (void)s; return 0; }
void ds4_session_rewind(ds4_session *s, int pos) { (void)s; (void)pos; }
int ds4_session_pos(ds4_session *s) { (void)s; return s->tokens.len; }
int ds4_session_ctx(ds4_session *s) { (void)s; return 64; }
int ds4_session_common_prefix(ds4_session *s, const ds4_tokens *prompt) { (void)s; (void)prompt; return 0; }
void ds4_session_invalidate(ds4_session *s) { (void)s; }
bool ds4_session_checkpoint_valid(const ds4_session *s) { (void)s; return false; }
ds4_think_mode ds4_think_mode_for_context(ds4_think_mode mode, int ctx_size) { (void)ctx_size; return mode; }
bool ds4_think_mode_parse_level(const char *text, ds4_think_mode *out) { (void)text; (void)out; return false; }
