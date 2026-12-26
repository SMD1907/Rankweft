"""Static host/device ABI for a 1024-row BGE-M3 sequence with 577 to 1024 valid tokens.

Modified from Gufo plan.py to use BGE-M3 post-LN and fused QKV. See NOTICE.
A and C offsets count BF16 values. B offsets count 9-byte BFP16 blocks.
"""

M, H, FFN, D = 1024, 1024, 4096, 64
M_TILE, N_TILE, K_TILE = 128, 128, 64
COLS, ROWS = 8, 4
ROW = 2 * H  # residual x followed by the projected output o
QKV = 3 * H
PIECE = M_TILE * N_TILE
OBJECT = 4608  # one 9216-byte weight transfer
CHUNK = 576  # 16 x 64 activations as BFP16 blocks
FF_TILES = FFN // N_TILE
LAYERS = 24


class Plan:
    def __init__(self, rows=M):
        if rows != M:
            raise ValueError('This kernel requires exactly 1024 physical rows')
        self.a_size = 2 * M * ROW
        self.b_size = self.c_size = self.out = 0
        self.plan = self._c(OBJECT)
        # Embedding normalization runs on the host. The first transfer keeps
        # the same format as later norms but the cores pass x through.
        self.first_norm = self._c(OBJECT)
        self.vectors = [[self._c(OBJECT) for _ in range(3)] for _ in range(LAYERS)]
        self.xn = self._c(M // 16 * PIECE)
        # Preserve the buffer offsets in the verified transaction, including
        # the original QKV workspace and the final padding.
        self._c((M + M_TILE) * QKV)
        self.ff = self._c(M // M_TILE * FF_TILES * PIECE)
        self.oh = M * H
        self.ao = self._c(4 * self.oh) + 3 * self.oh
        self.pieces = self._c(M // 16 * 4 * PIECE)
        self._c(4 * PIECE)
        self.phases = [dict(kind='norm', first=self.first_norm)]
        for layer, (qkv, norm, next_norm) in enumerate(self.vectors):
            self.phases.extend(
                [
                    self._gemm(H, QKV, 'xn', 'qs', (layer, 'qkv')),
                    # Reserved phase code. Its transfers now run in the projection.
                    dict(kind='qkv', first=qkv),
                    dict(kind='attn'),
                    self._gemm(H, H, 'heads', 'o', (layer, 'out'), bias=True),
                    dict(kind='norm', first=norm),
                    self._gemm(H, FFN, 'xn', 'ff', (layer, 'fc1'), bias=True, activate=True),
                    self._gemm(FFN, H, 'ff', 'o', (layer, 'fc2'), bias=True),
                    dict(kind='norm', first=next_norm),
                ]
            )

    def _c(self, count):
        at = self.c_size
        self.c_size += count
        return at

    def _gemm(self, k, n, a, c, what, bias=False, activate=False):
        at = self.b_size
        self.b_size += (k + bias * K_TILE) * n // 8
        return dict(kind='gemm', K=k, N=n, bias=bias, activate=activate, a=a, c=c, b=at, what=what)

    def layer_phases(self, layer):
        """Only weight and vector offsets advance inside the staged IRON loop."""
        for base, following in zip(self.phases[1:9], self.phases[9:17], strict=True):
            ph = dict(base)
            for key in ('b', 'first'):
                if key in base:
                    ph[key] = base[key] + layer * (following[key] - base[key])
            if ph.get('c') == 'qs':
                ph['first'] = self.vectors[0][0] + layer * (self.vectors[1][0] - self.vectors[0][0])
            yield ph

    def codes(self):
        """Nine words consumed by aud_next, with the last eight repeated per layer."""
        result = []
        for ph in self.phases[:9]:
            if ph['kind'] == 'gemm':
                sweep = ph['N'] // N_TILE // COLS
                steps = ph['K'] // K_TILE
                result.append(ph['activate'] << 3 | ph['bias'] << 4 | sweep << 5 | steps << 12)
            else:
                result.append({'norm': 17, 'qkv': 18, 'attn': 3}[ph['kind']])
        return result

    def write(self, path):
        with open(path, 'w', encoding='ascii') as f:
            f.write(f'M {M}\nprogram {M}\na_size {self.a_size}\nb_size {self.b_size}\n')
            f.write(f'c_size {self.c_size}\nout {self.out}\n')
            f.write(f'plan {self.plan} {" ".join(map(str, self.codes()))}\n')
            for ph in self.phases:
                if ph['kind'] == 'gemm':
                    layer, name = ph['what']
                    f.write(f'gemm {layer} {name} {ph["K"]} {ph["N"]} {ph["bias"]:d} {ph["b"]}\n')
            f.write(f'first_norm {self.first_norm}\n')
            for layer, offsets in enumerate(self.vectors):
                f.write(f'vectors {layer} {" ".join(map(str, offsets))}\n')
