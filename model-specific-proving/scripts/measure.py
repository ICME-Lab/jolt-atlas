#!/usr/bin/env python3
"""One-command baseline and reply-cost measurements. Python standard library only."""
from pathlib import Path
import argparse, datetime, json, os, re, shutil, signal, subprocess, sys, time, traceback

CRATE = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--resume', nargs='?', const='latest', help='resume saved measurements; default is latest run')
args = parser.parse_args()
PREVIOUS = None
if args.resume:
    if args.resume == 'latest':
        root = Path.home() / '.codex/measurements/model-specific-proving'
        candidates = sorted((p for p in root.glob('*') if (p/'results.json').exists() and (p/'tokens-2048.txt').exists()), reverse=True)
        if not candidates:
            parser.error('再開できる保存結果がありません')
        PREVIOUS = candidates[0]
    else:
        PREVIOUS = Path(args.resume).expanduser().resolve()
        if not (PREVIOUS/'results.json').exists():
            parser.error('指定先に results.json がありません')
OUT = Path.home() / '.codex/measurements/model-specific-proving' / datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
OUT.mkdir(parents=True)
MODEL = Path(os.environ.get('TMPDIR', '/tmp')) / 'atlas-clean-measurement-model'
ENV = dict(os.environ, CARGO_INCREMENTAL='1', RAYON_NUM_THREADS='11',
           COST_MODEL=str(MODEL), BASE_DATA=str(OUT))
ACTIVE = None
RESULTS = []
if PREVIOUS:
    RESULTS = [dict(record, source_run=record.get('source_run', str(PREVIOUS)))
               for record in json.loads((PREVIOUS/'results.json').read_text())
               if record.get('status') == 'OK' and record['name'] != 'build']
    for tokens in PREVIOUS.glob('tokens-*.txt'):
        shutil.copyfile(tokens, OUT/tokens.name)
    for n in (128, 256, 512, 1024, 2048):
        if any(r['name'] == f'prepare-head-{n}' for r in RESULTS):
            (OUT/str(n)).mkdir(exist_ok=True)
            for name in ('hidden.bin', 'selected.txt'):
                shutil.copyfile(PREVIOUS/str(n)/name, OUT/str(n)/name)
COMPLETED = {record['name'] for record in RESULTS}
LOG = (OUT / 'run.log').open('w', buffering=1)


def say(message):
    print(message, flush=True)
    LOG.write(message + '\n')


def stop_child():
    if ACTIVE is not None and ACTIVE.poll() is None:
        os.killpg(ACTIVE.pid, signal.SIGTERM)
        try:
            ACTIVE.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(ACTIVE.pid, signal.SIGKILL)
            ACTIVE.wait()


def interrupt(signum, frame):
    raise KeyboardInterrupt


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, interrupt)


def swap_mib():
    text = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
    return float(re.search(r'used = ([0-9.]+)M', text)[1])


def run_case(name, command, extra=None):
    global ACTIVE
    say(f'開始  {name}')
    start = time.monotonic()
    swap_start = swap_mib()
    next_report = 0
    record = dict(name=name, status='RUNNING')
    RESULTS.append(record)
    with (OUT / (name + '.log')).open('w') as log, (OUT / (name + '-usage.tsv')).open('w', buffering=1) as usage:
        usage.write('elapsed_s\tcpu_pct\trss_kib\tswap_mib\tdisk_free_gib\n')
        ACTIVE = subprocess.Popen(command, cwd=CRATE, env=dict(ENV, **(extra or {})),
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while ACTIVE.poll() is None:
                elapsed = time.monotonic() - start
                children = subprocess.run(['pgrep', '-P', str(ACTIVE.pid)], capture_output=True, text=True).stdout.split()
                ids = ','.join([str(ACTIVE.pid)] + children)
                rows = subprocess.run(['ps', '-o', 'pcpu=,rss=', '-p', ids], capture_output=True, text=True).stdout.splitlines()
                metrics = [list(map(float, row.split())) for row in rows if len(row.split()) == 2]
                cpu = sum(x[0] for x in metrics)
                rss = sum(x[1] for x in metrics) / 1024**2
                swap = swap_mib()
                free = shutil.disk_usage(CRATE).free / 1024**3
                usage.write(f'{elapsed:.2f}\t{cpu:.2f}\t{rss*1024**2:.0f}\t{swap:.2f}\t{free:.3f}\n')
                if elapsed >= next_report:
                    say(f'実行中 {name} | {elapsed:.0f}秒 | RSS {rss:.2f} GiB | CPU {cpu/100:.1f}コア分 | スワップ {swap/1024:.2f} GiB | 空き {free:.1f} GiB')
                    next_report = elapsed + 15
                reasons = []
                if rss > 13: reasons.append(f'RSS {rss:.2f} GiB が13 GiB超')
                if swap - swap_start > 4096: reasons.append(f'スワップ増加 {(swap-swap_start)/1024:.2f} GiB が4 GiB超')
                if free < 3: reasons.append(f'空き容量 {free:.2f} GiB が3 GiB未満')
                if elapsed > 3600: reasons.append('この処理が60分を超過')
                if reasons:
                    record.update(status='RESOURCE_STOP', reasons=reasons)
                    raise RuntimeError('資源制限による停止 ' + ' / '.join(reasons))
                time.sleep(1)
            code = ACTIVE.returncode
            if code:
                record.update(status='FAILED', exit_code=code)
                detail = (OUT / (name + '.log')).read_text(errors='replace')[-4000:]
                raise RuntimeError(f'{name} が終了コード {code} で失敗\n{detail}')
            record.update(status='OK', seconds=time.monotonic() - start)
        finally:
            stop_child()
            ACTIVE = None
    lines = (OUT / (name + '.log')).read_text(errors='replace').splitlines()
    selected = [line for line in lines if line.startswith(('FULL ', 'RESULT ', 'PREPARED ', 'PREPARATION_MATCH ')) or 'peak memory footprint' in line or 'maximum resident set size' in line]
    record['output'] = selected
    say(f'完了  {name} ({record["seconds"]:.1f}秒)')
    for line in selected: say('  ' + line)
    (OUT / 'results.json').write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False))


def build():
    module = CRATE / 'src/models/mod.rs'
    original = module.read_bytes()
    probe = Path(__file__).with_suffix('.rs').resolve()
    shutil.copyfile(probe, OUT / 'probe.rs')
    (OUT / 'models-mod.rs.backup').write_bytes(original)
    try:
        module.write_bytes(original + ('\n#[cfg(all(test, feature = "safetensors-weights"))]\n#[path = ' + json.dumps(str(probe)) + ']\nmod base_tps;\n').encode())
        run_case('build', ['cargo', 'test', '--offline', '--locked', '--features', 'safetensors-weights', '--lib', '--no-run', '--message-format=json'])
    finally:
        module.write_bytes(original)
    for line in (OUT / 'build.log').read_text().splitlines():
        try:
            item = json.loads(line)
            if item.get('executable'): return item['executable']
        except json.JSONDecodeError:
            pass
    raise RuntimeError('ビルドした実行ファイルが見つかりません')


def summary():
    say('\n総トークン数 | 証明時間 | 基準TPS | 検証時間 | peak footprint | 返信追加の推定秒/token')
    for record in RESULTS:
        line = next((x for x in record.get('output', []) if x.startswith('FULL ')), None)
        if line:
            v = dict(re.findall(r'(\w+)=([0-9.]+)', line))
            footprint = next((float(x.split()[0])/1024**3 for x in record['output'] if 'peak memory footprint' in x), None)
            peak = f'{footprint:.2f} GiB' if footprint is not None else '未取得'
            n = int(float(v['n']))
            times = {}
            for sample in RESULTS:
                if sample['name'].startswith(f'head-{n}-'):
                    result = next((x for x in sample.get('output', []) if x.startswith('RESULT ')), None)
                    if result:
                        fields = dict(re.findall(r'(\w+)=([0-9.]+)', result))
                        times[int(float(fields['rows']))] = float(fields['prove'])
            slope = f'{(times[n//2]-times[4])/(n//2-4):.4f}' if 4 in times and n//2 in times else '未取得'
            say(f'{n:>6} | {float(v["prove"]):.2f}秒 | {float(v["n"])/float(v["prove"]):.2f} | {float(v["verify"]):.2f}秒 | {peak} | {slope}')


status = 'FAILED'
code = 1
try:
    say(f'測定条件 Qwen3-0.6B全28層 / 11スレッド / FP119 / PCS 512行\n保存先 {OUT}')
    if not (MODEL / 'tokens-1024').exists():
        raise RuntimeError(f'既存モデルまたは入力がありません {MODEL}')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CRATE, text=True).strip()
    (OUT / 'revision.txt').write_text(revision + '\n')
    say('返信追加の係数は出力部分の単独測定からの推定です。全体基準は返信1トークン込みの実測です。')
    if PREVIOUS:
        say('再開元 ' + str(PREVIOUS))
        say('完了済みの条件は再実行しません。以前の結果も最後の表に含めます。')
        (OUT/'resumed-from.txt').write_text(str(PREVIOUS)+'\n')
    binary = build()
    def test(name, function, **extra):
        if name in COMPLETED:
            say('再利用 ' + name + '（完了済み）')
            return
        run_case(name, ['/usr/bin/time', '-l', binary, '--exact', 'models::base_tps::' + function, '--nocapture'], extra)
    test('check-preparation', 'check_preparation')
    for n in (128, 256, 512, 1024, 2048):
        data = OUT / str(n)
        data.mkdir(exist_ok=True)
        env = dict(COST_TOTAL=str(n), COST_DATA=str(data))
        test(f'prepare-{n}', 'prepare_baselines', **env)
        test(f'full-{n}', 'measure_full_baseline', **env)
        test(f'prepare-head-{n}', 'measure_greedy_cost', COST_PREPARE='1', **env)
        for r in (4, n//8, n//2):
            test(f'head-{n}-{r}', 'measure_greedy_cost', COST_ROWS=str(r), **env)
    status, code = 'COMPLETE', 0
except KeyboardInterrupt:
    status, code = 'INTERRUPTED', 130
    say('中断  操作または終了シグナルによって停止しました')
except Exception as error:
    say('失敗  ' + str(error))
    (OUT / 'error.txt').write_text(traceback.format_exc())
finally:
    stop_child()
    (OUT / 'results.json').write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False))
    (OUT / 'status.json').write_text(json.dumps(dict(status=status, exit_code=code), indent=2))
    summary()
    say('\n' + ('正常終了  全条件の証明生成・検証と返信追加コストの測定が完了しました。' if code == 0 else '異常終了  全条件の測定は完了していません。上の停止理由を参照してください。'))
    say('結果・ログ・メモリ推移の保存先 ' + str(OUT))
    LOG.close()
sys.exit(code)
