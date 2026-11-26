"""Launch one eight-H100 SSR training job and its local model services."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

from .paths import ROOT, resolve_paths
from .checkpoints import atomic_json
from .runtime import rpc


def load_settings(path):
    settings = resolve_paths(json.loads(Path(path).read_text()))
    placements = [settings[k] for k in ('actor_gpus', 'summary_gpus', 'judge_gpus')]
    if list(map(len, placements)) != [4, 2, 2]:
        raise ValueError('GPU placement requires 4 actor, 2 summary, and 2 judge devices')
    devices = [str(g) for group in placements for g in group]
    if len(set(devices)) != 8 or str(settings['retriever_gpu']) not in map(str, placements[0]):
        raise ValueError('Eight devices must be distinct; retrieval must colocate with the actor')
    if settings['questions'] * settings['rollouts'] % 16:
        raise ValueError('Training population must be divisible by 16')
    for name in ('steps', 'questions', 'rollouts', 'save_freq', 'weights_freq', 'summary_concurrency',
                 'summary_attempts', 'summary_timeout', 'summary_max_running_requests', 'judge_max_running_requests'):
        if settings[name] < 1:
            raise ValueError(name+' must be positive')
    if settings['weights_freq'] % settings['save_freq']:
        raise ValueError('weights_freq must be a multiple of save_freq')
    if settings['validation_batch_size'] is not None and settings['validation_batch_size'] < 1:
        raise ValueError('validation_batch_size must be positive or null')
    if settings['validation_manifest'] == settings['manifest']:
        raise ValueError('Validation requires a separate dataset manifest')
    if settings['summary_max_running_requests'] < settings['summary_concurrency']:
        raise ValueError('Summary server capacity must admit the configured concurrency')
    for role in ('summary', 'judge'):
        if not 0 < settings[role+'_mem_fraction_static'] < 1:
            raise ValueError(role+' memory fraction must be between zero and one')
    if settings['summary_port'] == settings['judge_port']:
        raise ValueError('Summary and judge ports must differ')
    for role in ('summary', 'judge'):
        settings[role+'_url'] = f'http://127.0.0.1:{settings[role+"_port"]}'
    return settings


def service_command(settings, role):
    model = settings['summary_model'] if role == 'summary' else settings['aux_model']
    name = 'Qwen3-32B' if role == 'summary' else 'Qwen3-VL-32B-Instruct'
    return [sys.executable, '-m', 'sglang.launch_server', '--model-path', model,
        '--served-model-name', name, '--host', '127.0.0.1', '--port', str(settings[role+'_port']),
        '--tp-size', '2', '--dtype', 'bfloat16', '--attention-backend', 'fa3',
        '--mm-attention-backend', 'fa3', '--context-length', str(settings['service_context_length']),
        '--mem-fraction-static', str(settings[role+'_mem_fraction_static']),
        '--max-running-requests', str(settings[role+'_max_running_requests']),
        '--disable-custom-all-reduce', '--enable-metrics', '--trust-remote-code']


def validate_host(settings):
    from .sglang_compat import ensure_compatibility
    ensure_compatibility(check_only=True)
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total',
                                    '--format=csv,noheader,nounits'], text=True).splitlines()
    devices = {}
    for row in rows:
        index, uuid, name, memory = [v.strip() for v in row.split(',')]
        devices[index] = devices[uuid] = (name, int(memory))
    for group in ('actor_gpus', 'summary_gpus', 'judge_gpus'):
        for gpu in settings[group]:
            name, memory = devices[str(gpu)]
            if 'H100' not in name or memory < 75000:
                raise ValueError('This profile requires eight H100 GPUs with at least 80 GB each')
    required = {'sglang': '0.5.6', 'transformers': '4.57.3', 'flash-attn': '2.8.3'}
    for package, version in required.items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'{package} must be {version}; run uv sync --locked')
    for key in ('actor_model', 'summary_model', 'aux_model', 'e5_model'):
        if not (Path(settings[key])/'config.json').is_file():
            raise FileNotFoundError(f'Missing model: {settings[key]}')
    for role in ('summary', 'judge'):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', settings[role+'_port']))


def worker_environment(settings, run, role, gpus):
    env = dict(os.environ)
    if role != 'trainer':
        env.pop('WANDB_API_KEY', None)
    env.pop('RAY_ADDRESS', None)
    for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
        env.pop(key, None)
    env['SSR_JUDGE_MAX_RETRIES'] = str(settings.get('judge_max_retries', 30))
    # Memory-saver hooks require the CUDA runtime from this environment first.
    cuda_lib = Path(sys.prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages/nvidia/cuda_runtime/lib'
    if cuda_lib.is_dir():
        env['LD_LIBRARY_PATH'] = str(cuda_lib) + (os.pathsep + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    root = Path(settings['root'])
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, gpus)), CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTHONUNBUFFERED='1', PYTHONHASHSEED='0', TOKENIZERS_PARALLELISM='false',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', NVTE_ALLOW_NONDETERMINISTIC_ALGO='0',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        SSR_RUN=str(run), SSR_EVENTS=str(run/(role+'-events.jsonl')),
        MARS_INFRA_FAILURE_FATAL='0',
        SGL_ENABLE_JIT_DEEPGEMM='0', SGLANG_ENABLE_JIT_DEEPGEMM='0',
        SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK='0', SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK='1',
        SSR_LIBRARY_PATH=settings['library'], SSR_CANDIDATES_PATH=str(run/'candidates.json'), MAX_PIXELS='8294400', MIN_PIXELS='65536',
        WANDB_MODE=settings['wandb_mode'], TMPDIR=str(root/'tmp'),
        HF_HOME=str(root/'cache/hf'), XDG_CACHE_HOME=str(root/'cache/xdg'))
    env.pop('SGLANG_VLM_CACHE_SIZE_MB', None)
    if role in ('summary', 'judge'):
        env.update(NCCL_NET_PLUGIN='none', NCCL_TUNER_PLUGIN='none')
    cache_size = settings.get('judge_vlm_cache_size_mb') if role == 'judge' else settings.get('rollout_vlm_cache_size_mb')
    if cache_size is not None:
        env['SGLANG_VLM_CACHE_SIZE_MB'] = str(cache_size)
    paths = [root.parent/'src', root, root/'vendor/verl', root/'vendor/native-summary']
    if role == 'retriever':
        paths.insert(0, Path(settings['faiss_runtime']))
    env['PYTHONPATH'] = os.pathsep.join(map(str, paths))
    if role == 'trainer':
        env['WANDB_RUN_ID'] = (run/'wandb-id.txt').read_text().strip()
        env['WANDB_RESUME'] = 'allow'
    else:
        env.pop('WANDB_RUN_ID', None)
        env.pop('WANDB_RESUME', None)
    return env


def validate_resume(run, world_size=4):
    """Reject incomplete checkpoint bundles before starting model services."""
    root = Path(run)/'checkpoints'
    step = int((root/'latest_checkpointed_iteration.txt').read_text())
    folder = root/f'global_step_{step}'
    required = [folder/name for name in ('complete.json', 'data.pt', 'rollout_rng.pt')]
    required += [folder/'actor'/f'{kind}_world_size_{world_size}_rank_{rank}.pt'
                 for kind in ('model', 'optim', 'extra_state') for rank in range(world_size)]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError('Incomplete checkpoint bundle: '+', '.join(missing))
    if json.loads((folder/'complete.json').read_text())['step'] != step:
        raise ValueError('Checkpoint marker and bundle step differ')
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT/'config/h100-8gpu.json'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--resume', action='store_true', help='Resume the latest full checkpoint in this run')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--steps', type=int)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.steps is not None:
        if args.steps < 1:
            parser.error('--steps must be positive')
        settings['steps'] = args.steps
    run = Path(args.run).expanduser().resolve()
    from .distributed import build_config
    from omegaconf import OmegaConf
    cfg = build_config(settings, run)
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    from .assets import check_manifest
    check_manifest(settings['manifest'])
    check_manifest(settings['validation_manifest'])
    validate_host(settings)
    if run.exists() and not args.resume:
        parser.error('Run already exists; use --resume or a new directory')
    if args.resume and not (run/'checkpoints/latest_checkpointed_iteration.txt').is_file():
        parser.error('No full checkpoint exists in this run')
    if args.resume:
        saved_step = validate_resume(run)
        if saved_step >= settings['steps']:
            parser.error('The saved run has already reached the requested total steps')
    run.mkdir(parents=True, exist_ok=True)
    lock = (run/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.resume:
        saved = json.loads((run/'settings.json').read_text())
        if any(saved.get(k) != v for k, v in settings.items() if k not in ('steps', 'wandb_mode')):
            raise ValueError('Resume settings differ from the saved training recipe')
    atomic_json(run/'settings.json', settings)
    atomic_json(run/'config.json', settings)
    if not (run/'wandb-id.txt').exists():
        (run/'wandb-id.txt').write_text(uuid.uuid4().hex[:16]+'\n')
    OmegaConf.save(cfg, run/'trainer.yaml')
    if not (run/'rpc.key').exists():
        (run/'rpc.key').write_bytes(os.urandom(32))
        (run/'rpc.key').chmod(0o600)
    root = Path(settings['root'])
    for directory in ('tmp', 'cache/hf', 'cache/xdg'):
        (root/directory).mkdir(parents=True, exist_ok=True)
    from verl.parallel_reasoning_decoding.build_candidates import build_candidates
    build_candidates(Path(settings['library']), settings['actor_model'], run/'candidates.json')
    from .provenance import snapshot_source
    snapshot_source(root, run)
    processes = {}
    commands = {}
    from .recovery import AuxiliaryRecovery
    recovery = AuxiliaryRecovery(settings.get("aux_restart_limit", 6))

    def launch(role, command, gpus):
        commands[role] = (command, gpus)
        with (run/(role+'.log')).open('a') as log:
            processes[role] = subprocess.Popen(command, cwd=root,
                env=worker_environment(settings, run, role, gpus), stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        return processes[role]

    def check_services():
        for role, process in list(processes.items()):
            if role != 'trainer' and process.poll() is not None:
                command, gpus = commands[role]
                recovery.recover(role, process, lambda: launch(role, command, gpus))

    def ready(role, url=None):
        deadline = time.monotonic()+2400
        while time.monotonic() < deadline:
            check_services()
            try:
                if url:
                    with urllib.request.urlopen(url+'/health', timeout=3) as response:
                        if response.status == 200:
                            return
                elif (run/(role+'.sock')).exists():
                    rpc(run, role, {'op': 'ping'}, timeout=3)
                    return
            except (OSError, TimeoutError):
                pass
            time.sleep(1)
        raise TimeoutError(role+' startup')

    def terminate(signum, frame):
        raise KeyboardInterrupt('Controller stopped')
    previous = signal.signal(signal.SIGTERM, terminate)
    monitor = None
    token_samplers = []
    status = {'status': 'starting'}
    atomic_json(run/'status.json', status)
    try:
        # Cloning FAISS needs temporary device memory. Finish before actor allocation.
        launch('retriever', [settings['retriever_python'], '-m', 'ssr_mars.retriever',
               '--config', str(run/'settings.json'), '--run', str(run)], [settings['retriever_gpu']])
        ready('retriever')
        for role in ('summary', 'judge'):
            launch(role, service_command(settings, role), settings[role+'_gpus'])
            ready(role, settings[role+'_url'])
            from .token_budget import HTTPMetricsBridge, TokenBudgetSampler
            token_samplers.append(TokenBudgetSampler(HTTPMetricsBridge(settings[role+'_url']), run, role))
        launch('search', [sys.executable, '-m', 'ssr_mars.h100', '--service', str(run)], [])
        ready('search')
        rpc(run, 'search', {'op': 'search', 'query': 'What is the capital of France?', 'scope': 'preflight'}, timeout=1800)
        trainer = launch('trainer', [sys.executable, '-m', 'ssr_mars.distributed',
                         '--config', str(run/'trainer.yaml')], settings['actor_gpus'])
        from .monitor import Monitor
        monitor = Monitor(run, processes)
        status = {'status': 'running', 'pid': trainer.pid}
        atomic_json(run/'status.json', status)
        while trainer.poll() is None:
            check_services()
            time.sleep(2)
        if trainer.returncode:
            raise RuntimeError(f'Trainer exited {trainer.returncode}; see trainer.log')
        marker = run/'checkpoints/latest_checkpointed_iteration.txt'
        if not marker.is_file() or int(marker.read_text()) != settings['steps']:
            raise RuntimeError('Trainer exited without the requested final checkpoint')
        status = {'status': 'complete', 'step': settings['steps']}
    except BaseException as error:
        status = {'status': 'error', 'error': repr(error)}
        raise
    finally:
        for sampler in token_samplers:
            sampler.close()
        for process in reversed(list(processes.values())):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if monitor:
            monitor.close()
        atomic_json(run/'status.json', status)
        signal.signal(signal.SIGTERM, previous)
        lock.close()


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--service':
        from .search_service import search_main
        folder = Path(sys.argv[2])
        search_main(json.loads((folder/'settings.json').read_text()), folder)
    else:
        main()
