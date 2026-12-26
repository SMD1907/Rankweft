"""Check ROCm and exec vLLM using the same isolated Python environment."""

import os
import sys
import sysconfig
from pathlib import Path


def main():
    amd_smi = Path(sysconfig.get_path('purelib')) / '_rocm_sdk_core' / 'share' / 'amd_smi'
    if amd_smi.is_dir():
        sys.path.insert(0, str(amd_smi))
        paths = os.environ.get('PYTHONPATH')
        os.environ['PYTHONPATH'] = str(amd_smi) + (os.pathsep + paths if paths else '')
    os.environ.setdefault('FLASH_ATTENTION_TRITON_AMD_ENABLE', 'TRUE')

    import torch
    from vllm.platforms import current_platform

    if not torch.version.hip or not torch.cuda.is_available() or not current_platform.is_rocm():
        raise SystemExit('Paddle requires vLLM ROCm and an accessible AMD GPU')
    result = torch.ones(8, device='cuda').sum().item()
    if result != 8:
        raise SystemExit('Paddle ROCm GPU preflight returned an unexpected result')
    print(f'[paddle] ROCm {torch.version.hip}: {torch.cuda.get_device_name(0)}', flush=True)
    if sys.argv[1:] != ['--check']:
        os.execv(sys.executable, [sys.executable, '-m', 'vllm.entrypoints.cli.main', *sys.argv[1:]])


if __name__ == '__main__':
    main()
