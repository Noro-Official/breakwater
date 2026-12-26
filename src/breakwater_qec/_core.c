/* Windowed, burst-aware union-find decoding.
 *
 * A context holds a matching graph whose detectors are sorted by round, one set of edge weights per burst
 * candidate (set 0 is the quiet model), and the detectors' log-likelihood ratios. For each window the
 * decoder picks the candidate the events seen so far support best, runs weighted union-find (Huang, Newman
 * and Brown, PRA 102, 012419) on the window with an open future boundary, commits the corrections that start
 * in the window's first `commit` rounds, and moves on. With correlations, a second pass lowers the weight of
 * edges that share an error mechanism with an edge the first pass used.
 *
 * Only the stable ABI (Python 3.11+) is used, so one wheel per platform serves every Python version.
 */
#define Py_LIMITED_API 0x030B0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NAME "breakwater_qec._core.graph"

typedef struct {
    int32_t nd, ne, nk, nr, np, window, commit, correlated;
    float threshold;
    /* graph */
    int32_t *start, *inc, *ea, *eb, *w, *pstart, *partner, *pw, *rfirst;
    uint64_t *obs;
    float *llr, *base; /* nd x nk, (nr + 1) x nk */
    /* scratch: every array is left clean between windows */
    int32_t *parent, *size, *next, *tail, *grown, *override, *order, *forest, *fnext, *fhead, *roots, *merge;
    int32_t *stack, *up, *corr, *ovlist, *gtouched, *rootedge, *frontier;
    uint8_t *parity, *bound, *seen, *synd;
    float *score;
} G;

static void freeg(G *g) {
    if (!g) return;
    void *all[] = {g->start, g->inc, g->ea, g->eb, g->w, g->pstart, g->partner, g->pw, g->rfirst, g->obs,
                   g->llr, g->base, g->parent, g->size, g->next, g->tail, g->grown, g->override, g->order,
                   g->forest, g->fnext, g->fhead, g->roots, g->merge, g->stack, g->up, g->corr, g->ovlist,
                   g->gtouched, g->rootedge, g->frontier, g->parity, g->bound, g->seen, g->synd, g->score};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) free(all[i]);
    free(g);
}

static void capsule_free(PyObject *c) { freeg((G *)PyCapsule_GetPointer(c, NAME)); }

static int32_t find(G *g, int32_t v) {
    while (g->parent[v] != v) {
        g->parent[v] = g->parent[g->parent[v]];
        v = g->parent[v];
    }
    return v;
}

static int32_t touch(G *g, int32_t v, int32_t n) {
    if (!g->seen[v]) {
        g->seen[v] = 1;
        g->parent[v] = v;
        g->size[v] = 1;
        g->next[v] = -1;
        g->tail[v] = v;
        g->parity[v] = g->synd[v];
        g->bound[v] = 0;
        g->rootedge[v] = -1;
        g->fhead[v] = -1;
        g->order[n++] = v;
    }
    return n;
}

/* Union-find on detectors [lo, hi) with weight set w and per-edge overrides. Fills corr with the chosen
 * edges and returns how many. Detectors at or after hi act as an open boundary. */
static int32_t unionfind(G *g, const int32_t *w, int32_t lo, int32_t hi) {
    int32_t n = 0, nf = 0, ng = 0, nc = 0;
    for (int32_t v = lo; v < hi; v++)
        if (g->synd[v]) n = touch(g, v, n);
    for (;;) {
        int32_t na = 0, step = INT32_MAX, nm = 0;
        for (int32_t i = 0; i < n; i++) {
            int32_t v = g->order[i];
            if (g->parent[v] == v && g->parity[v] && !g->bound[v]) g->roots[na++] = v;
        }
        if (!na) break;
        int32_t nx = 0;
        for (int32_t a = 0; a < na; a++) {
            int32_t r = g->roots[a], before = -1;
            for (int32_t v = r; v >= 0; v = g->next[v]) {
                int open = 0;
                for (int32_t j = g->start[v]; j < g->start[v + 1]; j++) {
                    int32_t e = g->inc[j];
                    if (g->ea[e] < lo) continue; /* decided by an earlier window */
                    int32_t u = g->ea[e] == v ? g->eb[e] : g->ea[e], both = 0;
                    if (u >= 0 && u < hi && g->seen[u]) {
                        int32_t ru = find(g, u);
                        if (ru == r) continue;
                        both = g->parity[ru] && !g->bound[ru];
                    }
                    int32_t slack = (g->override[e] >= 0 ? g->override[e] : w[e]) - g->grown[e];
                    if (slack < 0) slack = 0;
                    if (both) slack = (slack + 1) / 2;
                    if (slack < step) step = slack;
                    g->frontier[nx++] = e;
                    open = 1;
                }
                /* a vertex with no way out never gets one: leave it out of later sweeps */
                if (open || before < 0) before = v;
                else {
                    g->next[before] = g->next[v];
                    if (g->tail[r] == v) g->tail[r] = before;
                }
            }
        }
        if (step == INT32_MAX) goto peel; /* an isolated detector: nothing can explain it */
        for (int32_t i = 0; i < nx; i++) {
            int32_t e = g->frontier[i], we = g->override[e] >= 0 ? g->override[e] : w[e];
            int was = g->grown[e] < we;
            if (!g->grown[e] && step) g->gtouched[ng++] = e;
            g->grown[e] += step;
            if (g->grown[e] >= we && (was || !step)) g->merge[nm++] = e;
        }
        for (int32_t i = 0; i < nm; i++) {
            int32_t e = g->merge[i], a = g->ea[e], b = g->eb[e];
            if (b < 0 || b >= hi) { /* ea < eb, so only eb can lie beyond the window */
                int32_t r = find(g, a);
                if (!g->bound[r]) {
                    g->bound[r] = 1;
                    g->rootedge[r] = e;
                }
                continue;
            }
            n = touch(g, a, n);
            n = touch(g, b, n);
            int32_t x = find(g, a), y = find(g, b);
            if (x == y) continue;
            if (g->size[x] < g->size[y]) {
                int32_t t = x;
                x = y;
                y = t;
            }
            g->parent[y] = x;
            g->size[x] += g->size[y];
            g->next[g->tail[x]] = y;
            g->tail[x] = g->tail[y];
            g->parity[x] ^= g->parity[y];
            if (g->bound[y] && !g->bound[x]) {
                g->bound[x] = 1;
                g->rootedge[x] = g->rootedge[y];
            }
            /* spanning forest: each tree edge is stored once per endpoint */
            g->forest[2 * nf] = e;
            g->fnext[2 * nf] = g->fhead[a];
            g->fhead[a] = 2 * nf;
            g->forest[2 * nf + 1] = e;
            g->fnext[2 * nf + 1] = g->fhead[b];
            g->fhead[b] = 2 * nf + 1;
            nf++;
        }
    }
peel:
    for (int32_t i = 0; i < n; i++) {
        int32_t r = g->order[i];
        if (g->parent[r] != r) continue;
        int32_t be = g->rootedge[r], top = be >= 0 ? g->ea[be] : r, ns = 0, head = 0;
        g->stack[ns++] = top;
        g->up[top] = -1;
        while (head < ns) { /* breadth-first order, then peel it backwards */
            int32_t v = g->stack[head++];
            for (int32_t f = g->fhead[v]; f >= 0; f = g->fnext[f]) {
                int32_t e = g->forest[f];
                if (e == g->up[v]) continue;
                int32_t u = g->ea[e] == v ? g->eb[e] : g->ea[e];
                g->up[u] = e;
                g->stack[ns++] = u;
            }
        }
        /* parity[] is reused as the syndrome still to be moved towards the root */
        for (int32_t j = 0; j < ns; j++) g->parity[g->stack[j]] = g->synd[g->stack[j]];
        for (int32_t j = ns - 1; j > 0; j--) {
            int32_t v = g->stack[j];
            if (!g->parity[v]) continue;
            int32_t e = g->up[v], u = g->ea[e] == v ? g->eb[e] : g->ea[e];
            g->corr[nc++] = e;
            g->parity[u] ^= 1;
        }
        if (g->parity[top] && be >= 0) g->corr[nc++] = be;
    }
    for (int32_t i = 0; i < n; i++) g->seen[g->order[i]] = 0;
    for (int32_t i = 0; i < ng; i++) g->grown[g->gtouched[i]] = 0;
    return nc;
}

/* Decode the window starting at round s with candidate set k (0 = quiet); returns the committed flips. */
static uint64_t window(G *g, int32_t s, int32_t k) {
    int32_t end = s + g->window, cut = s + g->commit;
    if (end >= g->nr) {
        end = g->nr;
        cut = g->nr;
    }
    int32_t lo = g->rfirst[s], hi = g->rfirst[end], keep = g->rfirst[cut];
    const int32_t *w = g->w + (size_t)k * g->ne;
    int32_t nc = unionfind(g, w, lo, hi);
    if (g->correlated && nc > 1) {
        const int32_t *pw = g->pw + (size_t)k * g->np;
        int32_t no = 0;
        for (int32_t i = 0; i < nc; i++) {
            for (int32_t j = g->pstart[g->corr[i]]; j < g->pstart[g->corr[i] + 1]; j++) {
                int32_t e = g->partner[j], now = g->override[e] >= 0 ? g->override[e] : w[e];
                if (pw[j] >= now) continue;
                if (g->override[e] < 0) g->ovlist[no++] = e;
                g->override[e] = pw[j];
            }
        }
        if (no) nc = unionfind(g, w, lo, hi);
        for (int32_t i = 0; i < no; i++) g->override[g->ovlist[i]] = -1;
    }
    uint64_t flips = 0;
    for (int32_t i = 0; i < nc; i++) {
        int32_t e = g->corr[i];
        if (g->ea[e] >= keep) continue;
        flips ^= g->obs[e];
        g->synd[g->ea[e]] ^= 1;
        if (g->eb[e] >= 0) g->synd[g->eb[e]] ^= 1;
    }
    return flips;
}

/* Best candidate after `to` rounds: its index + 1 if it clears the threshold, else 0. */
static int32_t choose(G *g, int32_t to, float *best) {
    int32_t arg = 0;
    float top = -1e30f;
    const float *b = g->base + (size_t)to * g->nk;
    for (int32_t k = 0; k < g->nk; k++) {
        float v = g->score[k] + b[k];
        if (v > top) {
            top = v;
            arg = k;
        }
    }
    if (g->nk && top > *best) *best = top;
    return g->nk && top > g->threshold ? arg + 1 : 0;
}

static void *copy(Py_buffer *b, Py_ssize_t bytes, int *ok) {
    if (b->len != bytes) {
        *ok = 0;
        return NULL;
    }
    void *p = malloc(bytes ? bytes : 1);
    if (!p) *ok = 0;
    else memcpy(p, b->buf, bytes);
    return p;
}

static PyObject *make(PyObject *self, PyObject *args) {
    int nd, ne, nk, nr, np, win, commit, correlated;
    float threshold;
    Py_buffer b[12];
    (void)self;
    if (!PyArg_ParseTuple(args, "iiiiiiiify*y*y*y*y*y*y*y*y*y*y*y*", &nd, &ne, &nk, &nr, &np, &win, &commit,
                          &correlated, &threshold, &b[0], &b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7],
                          &b[8], &b[9], &b[10], &b[11]))
        return NULL;
    G *g = calloc(1, sizeof(G));
    int ok = g != NULL && nd >= 0 && ne >= 0 && nk >= 0 && nr >= 1 && np >= 0 && win >= 1 && commit >= 1 &&
             commit <= win;
    if (ok) {
        g->nd = nd, g->ne = ne, g->nk = nk, g->nr = nr, g->np = np, g->window = win, g->commit = commit;
        g->correlated = correlated, g->threshold = threshold;
        g->start = copy(&b[0], 4 * ((Py_ssize_t)nd + 1), &ok);
        g->inc = copy(&b[1], b[1].len, &ok);
        g->ea = copy(&b[2], 4 * (Py_ssize_t)ne, &ok);
        g->eb = copy(&b[3], 4 * (Py_ssize_t)ne, &ok);
        g->obs = copy(&b[4], 8 * (Py_ssize_t)ne, &ok);
        g->w = copy(&b[5], 4 * (Py_ssize_t)ne * (nk + 1), &ok);
        g->pstart = copy(&b[6], 4 * ((Py_ssize_t)ne + 1), &ok);
        g->partner = copy(&b[7], 4 * (Py_ssize_t)np, &ok);
        g->pw = copy(&b[8], 4 * (Py_ssize_t)np * (nk + 1), &ok);
        g->rfirst = copy(&b[9], 4 * ((Py_ssize_t)nr + 1), &ok);
        g->llr = copy(&b[10], 4 * (Py_ssize_t)nd * nk, &ok);
        g->base = copy(&b[11], 4 * ((Py_ssize_t)nr + 1) * nk, &ok);
    }
    /* reject inconsistent indices here, so the decoding loops need no checks */
    if (ok) {
        ok = g->start[0] == 0 && (Py_ssize_t)g->start[nd] * 4 == b[1].len && g->pstart[0] == 0 &&
             g->pstart[ne] == np && g->rfirst[0] == 0 && g->rfirst[nr] == nd;
        for (int32_t i = 0; ok && i < nd; i++) ok = g->start[i] <= g->start[i + 1];
        for (int32_t i = 0; ok && i < ne; i++)
            ok = g->pstart[i] <= g->pstart[i + 1] && g->ea[i] >= 0 && g->ea[i] < nd && g->eb[i] < nd &&
                 (g->eb[i] == -1 || g->eb[i] > g->ea[i]);
        for (int32_t i = 0; ok && i < nr; i++) ok = g->rfirst[i] <= g->rfirst[i + 1];
        for (int32_t v = 0; ok && v < nd; v++)
            for (int32_t j = g->start[v]; ok && j < g->start[v + 1]; j++)
                ok = g->inc[j] >= 0 && g->inc[j] < ne && (g->ea[g->inc[j]] == v || g->eb[g->inc[j]] == v);
        for (int32_t i = 0; ok && i < np; i++) ok = g->partner[i] >= 0 && g->partner[i] < ne;
        for (size_t i = 0; ok && i < (size_t)ne * (nk + 1); i++) ok = g->w[i] >= 1 && g->w[i] < (1 << 28);
        for (size_t i = 0; ok && i < (size_t)np * (nk + 1); i++) ok = g->pw[i] >= 1 && g->pw[i] < (1 << 28);
    }
    if (ok) {
        size_t v = (size_t)nd + 1, e = (size_t)ne + 1;
#define NEW(f, n, z) (g->f = calloc((n), (z)), ok = ok && g->f != NULL)
        NEW(parent, v, 4), NEW(size, v, 4), NEW(next, v, 4), NEW(tail, v, 4), NEW(order, v, 4);
        NEW(fhead, v, 4), NEW(roots, v, 4), NEW(stack, v, 4), NEW(up, v, 4), NEW(rootedge, v, 4);
        NEW(parity, v, 1), NEW(bound, v, 1), NEW(seen, v, 1), NEW(synd, v, 1);
        NEW(grown, e, 4), NEW(override, e, 4), NEW(gtouched, 2 * e, 4), NEW(frontier, 2 * e, 4), NEW(merge, 2 * e, 4);
        NEW(corr, e + v, 4), NEW(ovlist, e, 4), NEW(forest, 2 * v, 4), NEW(fnext, 2 * v, 4);
        NEW(score, (size_t)nk + 1, 4);
        if (ok)
            for (int32_t i = 0; i < ne; i++) g->override[i] = -1;
    }
    for (int i = 0; i < 12; i++) PyBuffer_Release(&b[i]);
    if (!ok) {
        freeg(g);
        PyErr_SetString(PyExc_ValueError, "inconsistent decoding graph, or out of memory");
        return NULL;
    }
    return PyCapsule_New(g, NAME, capsule_free);
}

/* decode(graph, events, flips, choice, best): whole shots, events in sorted detector order. */
static PyObject *decode(PyObject *self, PyObject *args) {
    PyObject *c;
    Py_buffer ev, fl, ch, be;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oy*w*w*w*", &c, &ev, &fl, &ch, &be)) return NULL;
    G *g = (G *)PyCapsule_GetPointer(c, NAME);
    PyObject *out = NULL;
    if (g) {
        Py_ssize_t n = fl.len / 8;
        if (ev.len != n * g->nd || fl.len != 8 * n || ch.len != 4 * n || be.len != 4 * n) {
            PyErr_SetString(PyExc_ValueError, "buffer sizes do not match the graph");
        } else {
            for (Py_ssize_t i = 0; i < n; i++) {
                uint64_t flips = 0;
                int32_t k = 0, seen = 0;
                float best = -1e30f;
                memcpy(g->synd, (const char *)ev.buf + i * g->nd, g->nd);
                memset(g->score, 0, 4 * (size_t)g->nk);
                /* scores need the raw events, which committing corrections changes: observe first */
                for (int32_t s = 0; s < g->nr; s += g->commit) {
                    int32_t to = s + g->window < g->nr ? s + g->window : g->nr;
                    if (g->nk) {
                        for (int32_t v = g->rfirst[seen]; v < g->rfirst[to]; v++)
                            if (((const char *)ev.buf)[i * g->nd + v]) {
                                const float *l = g->llr + (size_t)v * g->nk;
                                for (int32_t q = 0; q < g->nk; q++) g->score[q] += l[q];
                            }
                        k = choose(g, to, &best);
                    }
                    seen = to;
                    flips ^= window(g, s, k);
                    if (to == g->nr) break;
                }
                ((uint64_t *)fl.buf)[i] = flips;
                ((int32_t *)ch.buf)[i] = k - 1;
                ((float *)be.buf)[i] = best;
            }
            out = Py_NewRef(Py_None);
        }
    }
    PyBuffer_Release(&ev), PyBuffer_Release(&fl), PyBuffer_Release(&ch), PyBuffer_Release(&be);
    return out;
}

static PyObject *reset(PyObject *self, PyObject *c) {
    G *g = (G *)PyCapsule_GetPointer(c, NAME);
    (void)self;
    if (!g) return NULL;
    memset(g->synd, 0, (size_t)g->nd + 1);
    memset(g->score, 0, 4 * (size_t)g->nk);
    Py_RETURN_NONE;
}

/* push(graph, round, events): store one round's events (sorted detector order); returns the flips of the
 * window this round completes and the candidate used (-1 for the quiet model), or None. */
static PyObject *push(PyObject *self, PyObject *args) {
    PyObject *c;
    Py_buffer ev;
    int r;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oiy*", &c, &r, &ev)) return NULL;
    G *g = (G *)PyCapsule_GetPointer(c, NAME);
    PyObject *out = NULL;
    if (g) {
        if (r < 0 || r >= g->nr || ev.len != g->rfirst[r + 1] - g->rfirst[r]) {
            PyErr_SetString(PyExc_ValueError, "wrong round, or wrong number of detectors for it");
        } else {
            const uint8_t *x = ev.buf;
            int32_t v0 = g->rfirst[r], s = r + 1 - g->window;
            for (Py_ssize_t i = 0; i < ev.len; i++)
                if (x[i]) {
                    g->synd[v0 + i] ^= 1; /* earlier windows may already have flipped it */
                    const float *l = g->llr + (size_t)(v0 + i) * g->nk;
                    for (int32_t k = 0; k < g->nk; k++) g->score[k] += l[k];
                }
            int last = r + 1 == g->nr;
            if (last) { /* the final window starts at the first uncommitted round */
                s = 0;
                while (s + g->window < g->nr) s += g->commit;
            }
            if (last || (s >= 0 && s % g->commit == 0)) {
                float best = -1e30f;
                int32_t k = choose(g, r + 1, &best);
                uint64_t f = window(g, s, k);
                out = Py_BuildValue("Ki", (unsigned long long)f, (int)(k - 1));
            } else {
                out = Py_NewRef(Py_None);
            }
        }
    }
    PyBuffer_Release(&ev);
    return out;
}

/* score(events, llr, base, arg, top): for each shot (row of 0/1 bytes), the candidate k with the largest
 * base[k] + sum of llr[d][k] over the detectors d that fired, and that largest value. */
static PyObject *score(PyObject *self, PyObject *args) {
    Py_buffer ev, l, b, a, t;
    (void)self;
    if (!PyArg_ParseTuple(args, "y*y*y*w*w*", &ev, &l, &b, &a, &t)) return NULL;
    Py_ssize_t n = a.len / 4, nk = b.len / 4, nd = nk ? l.len / (4 * nk) : 0;
    PyObject *out = NULL;
    float *acc = NULL;
    if (a.len != 4 * n || t.len != 4 * n || nk < 1 || l.len != 4 * nk * nd || ev.len != n * nd)
        PyErr_SetString(PyExc_ValueError, "buffer sizes do not match");
    else if (!(acc = malloc(4 * nk)))
        PyErr_NoMemory();
    else {
        const float *llr = l.buf;
        Py_BEGIN_ALLOW_THREADS;
        for (Py_ssize_t i = 0; i < n; i++) {
            const uint8_t *x = (const uint8_t *)ev.buf + i * nd;
            memcpy(acc, b.buf, 4 * nk);
            for (Py_ssize_t d = 0; d < nd; d++) {
                uint64_t w;
                if (d + 8 <= nd && (memcpy(&w, x + d, 8), w == 0)) {
                    d += 7;
                    continue;
                }
                if (!x[d]) continue;
                const float *row = llr + d * nk;
                float *restrict s = acc;
                for (Py_ssize_t k = 0; k < nk; k++) s[k] += row[k];
            }
            float best = acc[0];
            for (Py_ssize_t k = 1; k < nk; k++) best = acc[k] > best ? acc[k] : best;
            int32_t arg = 0;
            while (acc[arg] != best && arg + 1 < nk) arg++;
            ((int32_t *)a.buf)[i] = arg;
            ((float *)t.buf)[i] = best;
        }
        Py_END_ALLOW_THREADS;
        out = Py_NewRef(Py_None);
    }
    free(acc);
    PyBuffer_Release(&ev), PyBuffer_Release(&l), PyBuffer_Release(&b), PyBuffer_Release(&a), PyBuffer_Release(&t);
    return out;
}

/* Sum of quiet weights of the errors last matched, and add their gains to acc. */
static int64_t weigh(G *g, int32_t nc, const int16_t *gain, Py_ssize_t nk, int32_t *restrict acc) {
    int64_t w = 0;
    for (int32_t j = 0; j < nc; j++) {
        int32_t e = g->corr[j];
        const int16_t *row = gain + (size_t)e * nk;
        w += g->w[e];
        for (Py_ssize_t k = 0; k < nk; k++) acc[k] += row[k];
    }
    return w;
}

static int32_t argmax(const int32_t *x, Py_ssize_t n) {
    int32_t a = 0;
    for (int32_t k = 1; k < n; k++) a = x[k] > x[a] ? k : a;
    return a;
}

/* explain(graph, events, gain, base, arg, top): how much better a burst explains each shot than noise does.
 *
 * 1. Match under the quiet weights; find the candidate that makes those errors likeliest.
 * 2. Match again under that candidate's weights, and once more pick the best candidate for those errors.
 * The evidence is the best log-likelihood found for a burst minus the best found for the quiet model. Units
 * are those of the weights (graph and gain use the same scale). */
static PyObject *explain(PyObject *self, PyObject *args) {
    PyObject *c;
    Py_buffer ev, gn, b, a, t;
    int passes;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oy*y*y*w*w*i", &c, &ev, &gn, &b, &a, &t, &passes)) return NULL;
    G *g = (G *)PyCapsule_GetPointer(c, NAME);
    PyObject *out = NULL;
    int32_t *acc = NULL, *w = NULL;
    Py_ssize_t n = a.len / 4, nk = b.len / 4;
    if (!g) {
    } else if (a.len != 4 * n || t.len != 4 * n || nk < 1 || b.len != 4 * nk || ev.len != n * g->nd ||
               gn.len != 2 * nk * (Py_ssize_t)g->ne)
        PyErr_SetString(PyExc_ValueError, "buffer sizes do not match the graph");
    else if (!(acc = malloc(4 * nk)) || !(w = malloc(4 * ((size_t)g->ne + 1))))
        PyErr_NoMemory();
    else {
        const int16_t *gain = gn.buf;
        for (Py_ssize_t i = 0; i < n; i++) {
            memcpy(g->synd, (const char *)ev.buf + i * g->nd, g->nd);
            memcpy(acc, b.buf, 4 * nk);
            int64_t quiet = weigh(g, unionfind(g, g->w, 0, g->nd), gain, nk, acc);
            int32_t arg = argmax(acc, nk);
            int64_t burst = acc[arg] - quiet; /* log-likelihoods, up to the same constant */
            for (int p = 0; p < passes; p++) {
                for (int32_t e = 0; e < g->ne; e++) {
                    int32_t v = g->w[e] - gain[(size_t)e * nk + arg];
                    w[e] = v < 1 ? 1 : v;
                }
                memcpy(acc, b.buf, 4 * nk);
                int64_t q = weigh(g, unionfind(g, w, 0, g->nd), gain, nk, acc);
                int32_t k = argmax(acc, nk), same = k == arg;
                if (q < quiet) quiet = q;
                if (acc[k] - q > burst) burst = acc[k] - q, arg = k;
                if (same) break;
            }
            ((int32_t *)a.buf)[i] = arg;
            ((int32_t *)t.buf)[i] = (int32_t)(burst + quiet);
        }
        out = Py_NewRef(Py_None);
    }
    free(acc), free(w);
    PyBuffer_Release(&ev), PyBuffer_Release(&gn), PyBuffer_Release(&b), PyBuffer_Release(&a), PyBuffer_Release(&t);
    return out;
}

/* weigh_all(graph, events, gain, base, out): match each shot under the quiet weights once, and write the
 * log-likelihood ratio of the errors found (every candidate against ordinary noise) to out, shots x candidates. */
static PyObject *weigh_all(PyObject *self, PyObject *args) {
    PyObject *c;
    Py_buffer ev, gn, b, o;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oy*y*y*w*", &c, &ev, &gn, &b, &o)) return NULL;
    G *g = (G *)PyCapsule_GetPointer(c, NAME);
    PyObject *out = NULL;
    Py_ssize_t nk = b.len / 4, n = nk ? o.len / (4 * nk) : 0;
    if (!g) {
    } else if (nk < 1 || o.len != 4 * nk * n || b.len != 4 * nk || ev.len != n * g->nd ||
               gn.len != 2 * nk * (Py_ssize_t)g->ne)
        PyErr_SetString(PyExc_ValueError, "buffer sizes do not match the graph");
    else {
        for (Py_ssize_t i = 0; i < n; i++) {
            int32_t *acc = (int32_t *)o.buf + i * nk;
            memcpy(g->synd, (const char *)ev.buf + i * g->nd, g->nd);
            memcpy(acc, b.buf, 4 * nk);
            weigh(g, unionfind(g, g->w, 0, g->nd), gn.buf, nk, acc);
        }
        out = Py_NewRef(Py_None);
    }
    PyBuffer_Release(&ev), PyBuffer_Release(&gn), PyBuffer_Release(&b), PyBuffer_Release(&o);
    return out;
}

/* m <- ((1 - forget) m + forget) exp(x), scaled down as a whole when its largest entry passes cap. */
static void remember_step(float *restrict m, const float *restrict x, Py_ssize_t nk, float forget, float cap) {
    float hi = x[0], keep = 1.0f - forget, top = 0;
    for (Py_ssize_t k = 1; k < nk; k++) hi = x[k] > hi ? x[k] : hi;
    const float shift = hi > 40.0f ? hi - 40.0f : 0.0f; /* the same factor for all, so no order changes */
    for (Py_ssize_t k = 0; k < nk; k++) {
        /* exp(y) = 2^i 2^f, with a polynomial for 2^f on [0, 1) (relative error below 1e-6) */
        float y = x[k] - shift;
        y = (y < -80.0f ? -80.0f : y) * 1.44269504f;
        int32_t i = (int32_t)y;
        i -= (float)i > y;
        float f = y - (float)i;
        float p = 1.8775767e-3f;
        p = p * f + 8.9893397e-3f;
        p = p * f + 5.5826318e-2f;
        p = p * f + 2.4015361e-1f;
        p = p * f + 6.9315308e-1f;
        p = p * f + 9.9999994e-1f;
        int32_t b = (i + 127) * (1 << 23);
        float e;
        memcpy(&e, &b, 4);
        m[k] = (m[k] * keep + forget) * (p * e);
    }
    for (Py_ssize_t k = 0; k < nk; k++) top = m[k] > top ? m[k] : top;
    if (top > cap)
        for (Py_ssize_t k = 0; k < nk; k++) m[k] *= cap / top;
}

/* remember(x, m, later, arg, value, forget, cap, backward)
 *
 * x: shots x candidates, tilted log-likelihood ratios (float32); m: one float32 per candidate, the memory, updated.
 * Forward: after each shot, the candidate with the most evidence and the mean evidence. A nonempty `later`
 * (shots x candidates) multiplies the evidence. Backward: runs from the last shot to the first, and fills the first
 * rows of `later` with the evidence of the shots after each one; arg and value are not used. */
static PyObject *remember(PyObject *self, PyObject *args) {
    Py_buffer xb, mb, lb, ab, vb;
    float forget, cap;
    int backward;
    (void)self;
    if (!PyArg_ParseTuple(args, "y*w*w*w*w*ffp", &xb, &mb, &lb, &ab, &vb, &forget, &cap, &backward)) return NULL;
    PyObject *out = NULL;
    const Py_ssize_t nk = mb.len / 4, n = nk ? xb.len / (4 * nk) : 0, rows = nk ? lb.len / (4 * nk) : 0;
    const float *x = xb.buf;
    float *m = mb.buf, *later = lb.buf;
    if (nk < 1 || xb.len != 4 * nk * n || lb.len != 4 * nk * rows || rows > n ||
        (!backward && (ab.len != 4 * n || vb.len != 4 * n || (rows && rows != n))))
        PyErr_SetString(PyExc_ValueError, "buffer sizes do not match");
    else {
        Py_BEGIN_ALLOW_THREADS;
        if (backward) {
            for (Py_ssize_t t = n - 1; t >= 0; t--) {
                if (t < rows)
                    for (Py_ssize_t k = 0; k < nk; k++) later[t * nk + k] = m[k] * (1.0f - forget) + forget;
                remember_step(m, x + t * nk, nk, forget, cap);
            }
        } else {
            for (Py_ssize_t t = 0; t < n; t++) {
                remember_step(m, x + t * nk, nk, forget, cap);
                const float *w = rows ? later + t * nk : NULL;
                double sum = 0;
                float best = -1;
                int32_t arg = 0;
                for (Py_ssize_t k = 0; k < nk; k++) {
                    float v = w ? m[k] * w[k] : m[k];
                    sum += v;
                    if (v > best) best = v, arg = (int32_t)k;
                }
                ((int32_t *)ab.buf)[t] = arg;
                ((float *)vb.buf)[t] = (float)(sum / (double)nk);
            }
        }
        Py_END_ALLOW_THREADS;
        out = Py_NewRef(Py_None);
    }
    PyBuffer_Release(&xb), PyBuffer_Release(&mb), PyBuffer_Release(&lb), PyBuffer_Release(&ab), PyBuffer_Release(&vb);
    return out;
}

static PyMethodDef methods[] = {{"explain", explain, METH_VARARGS, "Best candidate, from the errors matched."},
                                {"weigh_all", weigh_all, METH_VARARGS, "Evidence for every candidate."},
                                {"remember", remember, METH_VARARGS, "Carry evidence from shot to shot."},
                                {"score", score, METH_VARARGS, "Best candidate of each shot."},
                                {"make", make, METH_VARARGS, "Build a decoding graph."},
                                {"decode", decode, METH_VARARGS, "Decode whole shots."},
                                {"reset", reset, METH_O, "Start a new shot."},
                                {"push", push, METH_VARARGS, "Feed one round of the current shot."},
                                {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_core", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
