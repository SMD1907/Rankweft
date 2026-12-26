"""BGE-M3 plans shared by discovery, IPC routing checks and the XRT profiler."""

# Order matches Rust Route IDs. The fifth ID shares the resident full plan.
ROUTES = ('masked', 'full', 'mixed', 'plain576')
GRAPHS = dict(zip(ROUTES, ('meta.json', 'full.json', 'mixed.json', 'plain576.json'), strict=True))
WIRE_ROUTES = (*ROUTES, 'resident_masked')
LIMIT = 1024
RESIDENT_ENV = 'RANKWEFT_XDNA_RESIDENT'
RESIDENT_PROVIDER = 'XRT AIE2P'


def has_short_plans(profile):
    paths = [profile / GRAPHS[name] for name in ROUTES[2:]]
    if all(path.is_file() for path in paths):
        return True
    if any(path.exists() or path.is_symlink() for path in paths):
        raise RuntimeError('Expected both mixed.json and plain576.json')
    return False


def counter_names(short, resident):
    names = ROUTES if short else ROUTES[:2]
    return (*names, 'resident_masked') if resident else names


def expected_route(length, short, resident=False):
    if resident and 577 <= length < LIMIT:
        return 'resident_masked'
    if short and length <= 576:
        return 'mixed' if length < 576 else 'plain576'
    return 'full' if length == LIMIT else 'masked'


def warmup_lengths(short, resident=False):
    if short:
        return (3, 576, 577, LIMIT)
    return (3, 577, LIMIT) if resident else (3, LIMIT)
