"""Generate one IRON program for a right-padded, 1024-row BGE-M3 sequence.

Modified from Gufo qwen3aud.py. The projections emit packed attention inputs
directly and every DMA task waits for completion before reuse. See NOTICE.
"""

from functools import partial

import aie.iron as iron
import numpy as np
import plan as P
from aie.dialects.aiex import v8bfp16ebs8
from aie.helpers.taplib import TensorAccessPattern as TAP
from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import from_name
from ml_dtypes import bfloat16
from plan import COLS, ROWS, M


def encoder(plan):
    m, k, n = P.M_TILE, P.K_TILE, P.N_TILE

    A_l2_ty = np.ndarray[(m, k // 8), np.dtype[v8bfp16ebs8]]
    B_l2_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l2_ty = np.ndarray[(ROWS * m, n), np.dtype[bfloat16]]
    A_l1_ty = np.ndarray[(m // 4, k // 8), np.dtype[v8bfp16ebs8]]
    B_l1_ty = np.ndarray[(k, n // 8), np.dtype[v8bfp16ebs8]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[bfloat16]]
    cnt_ty = np.ndarray[(16,), np.dtype[np.int32]]

    def ext(name, args):
        return Kernel(name, 'bge.o', args)

    fns = [
        ext('zero_kernel', [C_l1_ty]),
        ext('matmul_vectorized_different_datatypes', [A_l1_ty, B_l1_ty, C_l1_ty]),
        ext('aud_plan', [B_l1_ty, np.int32]),
        ext('aud_next', [cnt_ty]),
        ext('aud_vectors', [B_l1_ty]),
        ext('aud_pick', [cnt_ty, B_l1_ty]),
        ext('aud_epilogue', [C_l1_ty]),
        ext('aud_norm', [B_l1_ty, C_l1_ty]),
        ext('aud_attn_round', []),
        ext('aud_attn_q', [B_l1_ty, C_l1_ty]),
        ext('aud_attn_kv', [B_l1_ty, C_l1_ty]),
        ext('aud_attn_out', [C_l1_ty]),
    ]

    A_l3l2, A_l2l1, B_l3l2, B_l2l1, C_l2l3 = [], [], [], [], []
    C_l1l2 = [[] for _ in range(ROWS)]
    # Four row streams fan out to all columns. Weights fan out within a column.
    for row in range(ROWS):
        f = ObjectFifo(A_l2_ty, name=f'A_L3L2_{row}', depth=8)
        A_l3l2.append(f)
        A_l2l1.append(f.cons().forward(obj_type=A_l1_ty, name=f'A_L2L1_{row}', depth=2))
    for col in range(COLS):
        f = ObjectFifo(B_l2_ty, name=f'B_L3L2_{col}', depth=8)
        B_l3l2.append(f)
        B_l2l1.append(f.cons().forward(obj_type=B_l1_ty, name=f'B_L2L1_{col}', depth=2))
    c_dims = TAP.full((m, n)).tile((8, 8)).inverse()
    for col in range(COLS):
        f = ObjectFifo(C_l2_ty, name=f'C_L2L3_{col}', depth=2, to_stream=c_dims)
        C_l2l3.append(f)
        parts = f.prod().join(
            [m * n * i for i in range(ROWS)],
            obj_types=[C_l1_ty] * ROWS,
            names=[f'C_L1L2_{col}_{row}' for row in range(ROWS)],
            depths=[1] * ROWS,
        )
        for j in range(ROWS):
            C_l1l2[j].append(parts[j])

    def make_core(q):
        def core_fn(
            in_a,
            in_b,
            out_c,
            cnt,
            zero,
            matmul,
            read_plan,
            nxt,
            vectors,
            pick,
            epilogue,
            norm,
            attn_round,
            attn_q,
            attn_kv,
            attn_out,
        ):
            def each(fifo, count, fn):
                for _ in range_(count):
                    x = fifo.acquire(1)
                    fn(x)
                    fifo.release(1)

            def each_a(count, fn):
                each(in_a, count, fn)

            def each_b(count, fn):
                each(in_b, count, fn)

            def rows(count, per_object, fn):
                for _ in range_(count):
                    o = out_c.acquire(1)
                    each_b(per_object, lambda x, o=o: fn(x, o))
                    out_c.release(1)

            def product(wb, acc):
                pick(cnt, wb)
                each_a(cnt[7], lambda xa: matmul(xa, wb, acc))

            each_b(1, lambda x: read_plan(x, q))
            for _ in range_(len(plan.phases)):
                nxt(cnt)
                each_b(cnt[3], vectors)
                for _ in range_(cnt[0]):
                    acc = out_c.acquire(1)
                    zero(acc)
                    each_b(cnt[1], lambda wb, acc=acc: product(wb, acc))
                    epilogue(acc)
                    out_c.release(1)
                rows(cnt[2], 16, norm)
                for _ in range_(cnt[5]):
                    o = out_c.acquire(1)
                    attn_round()
                    each_b(2, lambda x, o=o: attn_q(x, o))
                    each_b(cnt[6], lambda x, o=o: attn_kv(x, o))
                    attn_out(o)
                    out_c.release(1)

        return core_fn

    workers = [
        Worker(
            make_core(row),
            [
                A_l2l1[row].cons(),
                B_l2l1[col].cons(),
                C_l1l2[row][col].prod(),
                Buffer(cnt_ty, name=f'cnt_{row}_{col}'),
                *fns,
            ],
            stack_size=0xE00,
        )
        for row in range(ROWS)
        for col in range(COLS)
    ]

    size = {'a': plan.a_size, 'b': plan.b_size, 'c': plan.c_size}
    types = [
        np.ndarray[(size['a'],), np.dtype[bfloat16]],
        np.ndarray[(size['b'],), np.dtype[v8bfp16ebs8]],
        np.ndarray[(size['c'],), np.dtype[bfloat16]],
    ]

    def sequence(a, b, c, A_prods, B_prods, C_conses):
        buf = {'a': a, 'b': b, 'c': c}

        def fill(fifo, src, at, sizes, strides, tg):
            fifo.fill(buf[src], tap=TAP((size[src],), at, sizes, strides), group=tg, wait=True)

        def drain(col, dst, at, sizes, strides, tg):
            C_conses[col].drain(buf[dst], tap=TAP((size[dst],), at, sizes, strides), group=tg, wait=True)

        def object_first(at, tg):
            for col in range(COLS):
                fill(B_prods[col], 'c', at, [1, 1, 9, 512], [0, 0, 512, 1], tg)

        # Each phase: its task groups, as functions that start what depends on
        # nothing before the phase (the weights), and the rest.

        def norm(ph):
            groups = M // 32

            def early(r, tg):
                if r == 0:
                    object_first(ph['first'], tg)

            def rest(r, tg):
                for col in range(COLS):
                    g = r * COLS + col
                    fill(B_prods[col], 'a', g * 32 * P.ROW, [1, 16, 9, 512], [0, 2 * P.ROW, 512, 1], tg)
                    # All sixteen inputs are consumed before the corresponding
                    # residual stream is released back into the same A rows.
                    drain(col, 'c', plan.xn + 2 * g * P.PIECE, [1, 1, 32, 1024], [0, 0, 1024, 1], tg)
                    drain(col, 'a', g * 32 * P.ROW, [1, 1, 32, 1024], [0, 0, P.ROW, 1], tg)

            return [(partial(early, r), partial(rest, r)) for r in range(groups // COLS)]

        def attention(ph):
            def rest(r, tg):
                for col in range(COLS):
                    # chunks of the pieces of 16 rows each
                    piece = plan.pieces + (col >> 1) * P.PIECE
                    fill(
                        B_prods[col],
                        'c',
                        piece + r * 8 * 4 * P.PIECE + (col & 1) * 2048,
                        [1, 8, 2, P.CHUNK],
                        [0, 4 * P.PIECE, 1024, 1],
                        tg,
                    )
                    fill(
                        B_prods[col],
                        'c',
                        piece + 4096 + (col & 1) * 2048,
                        [M // 16, 2, 2, P.CHUNK],
                        [4 * P.PIECE, 4096, 1024, 1],
                        tg,
                    )
                    # per core three junk quarters, then 64 rows of head 2 col + q % 2
                    for half in range(2):
                        drain(
                            col,
                            'c',
                            plan.ao - 3 * plan.oh + 2 * col * M * P.D + (2 * r + half) * 4096,
                            [2, 4, 4, 1024],
                            [M * P.D, plan.oh, 1024, 1],
                            tg,
                        )

            return [(lambda tg: None, partial(rest, r)) for r in range(M // 128)]

        def product(ph):
            K, N = ph['K'], ph['N']
            n_ct = N // n // COLS
            n_rt = M // m // ROWS
            k_steps = K // k + ph['bias']

            def a_tap(rt):
                if ph['a'] == 'xn':  # [K steps][row groups]
                    return plan.xn + rt * 8 * P.PIECE, [1, K // k, 8, P.CHUNK], [0, 1024, P.PIECE, 1]
                if ph['a'] == 'heads':
                    return plan.ao + rt * 8 * 1024, [1, K // k, 8, P.CHUNK], [0, M * P.D, 1024, 1]
                return (
                    plan.ff + rt * P.FF_TILES * P.PIECE,
                    [K // n, 2, 8, P.CHUNK],
                    [P.PIECE, P.CHUNK, 2 * P.CHUNK, 1],
                )

            def c_tap(rt, ct):
                if ph['c'] == 'qs':
                    # The column emits two adjacent heads per group of 16 rows.
                    kind, col = divmod(ct, COLS)
                    piece = plan.pieces + (rt * 8 * 4 + (col >> 1)) * P.PIECE
                    at = piece + kind * 4096 + (col & 1) * 2048
                    return ('c', at, [1, 32, 2, 1024], [0, 4 * P.PIECE, 1024, 1])
                if ph['c'] == 'ff':
                    at = plan.ff + (rt * P.FF_TILES + ct) * P.PIECE
                    return ('c', at, [1, ROWS, 16, 1024], [0, P.FF_TILES * P.PIECE, 1024, 1])
                at = P.H + rt * m * P.ROW + ct * n
                return ('a', at, [1, ROWS, m, n], [0, m * P.ROW, P.ROW, 1])

            def early(rt, g, tg):
                for col in range(COLS):
                    # per k step an object of each column tile
                    tile = n * k_steps * k // 8
                    fill(
                        B_prods[col],
                        'b',
                        ph['b'] + (g * COLS + col) * tile,
                        [k_steps, 1, 8, n * k // 64],
                        [n * k // 8, tile, n * k // 64, 1],
                        tg,
                    )
                    if ph['c'] == 'qs':
                        # Only the first 128 values are consumed by aud_pick.
                        bias = ph['first'] + (g * COLS + col) * 128
                        fill(B_prods[col], 'c', bias, [1, 1, 9, 512], [0, 0, 512, 1], tg)

            def rest(rt, g, tg):
                first = rt * ROWS
                for fifo, stream in enumerate(A_prods):
                    fill(stream, 'c', *a_tap(first + fifo), tg)
                for col in range(COLS):
                    drain(col, *c_tap(first, g * COLS + col), tg)

            return [(partial(early, rt, g), partial(rest, rt, g)) for rt in range(n_rt) for g in range(n_ct)]

        def run(phases):
            """A shim tile holds 16 buffer descriptors and a channel's queue four
            tasks: at most two groups of a phase are under way. The next phase
            waits for all of them, except for what comes early."""
            pending = []
            for ph in phases:
                if ph['kind'] == 'qkv':
                    continue
                groups = {'norm': norm, 'attn': attention, 'gemm': product}
                for i, (early, rest) in enumerate(groups[ph['kind']](ph)):
                    while len(pending) > 1:
                        pending.pop(0).finish()
                    tg = TaskGroup()
                    early(tg)
                    if i == 0:
                        while pending:
                            pending.pop(0).finish()
                    rest(tg)
                    pending.append(tg)
            while pending:
                pending.pop(0).finish()

        tg = TaskGroup()
        object_first(plan.plan, tg)
        tg.finish()
        run(plan.phases[:1])
        # The layer schedule is identical; only weight and bias offsets
        # advance. Keep it rolled while IRON builds and verifies the module.
        for layer in range_(P.LAYERS):
            run(plan.layer_phases(layer))

    rt = Runtime(
        sequence, types + [[f.prod() for f in A_l3l2], [f.prod() for f in B_l3l2], [f.cons() for f in C_l2l3]]
    )
    return Program(from_name('npu2', n_cols=None), rt, workers=workers).resolve_program()


if __name__ == '__main__':
    iron.set_current_device(from_name('npu2', n_cols=None))
    layout = P.Plan()
    layout.write('out/bge_1024_plan.txt')
    print(encoder(layout))
