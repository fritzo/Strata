"""Live parity and latency test on a Mac for opt-in forked-prefix scoring
(--fork-slots W --fork-max-branch L, PREFIX / APPEND / FSCORE in strata-inkling --serve).

Checks:
  1. Default mode (no --fork-slots): HELLO omits fork_slots, PREFIX returns ERR.
  2. Short prefix (P=200 < swa_win) and SWA-wrapping prefix (P=1200 > swa_win):
     - Both M <= 32 (split-K forked attention) and M > 32 (non-split-K forked attention)
     - Multi-wave execution (n_branches > fork_slots)
     - Empty branch ('-')
     - mode=logit, mode=logprob, and branch_lp=1
     All match cold solo prefill of [prefix + branch_i] within floating-point tolerance.
  3. Slot-0 immutability: repeated FSCORE gives identical outputs, and APPEND followed by
     FSCORE matches cold solo prefill of [prefix + append + branch_i].
  4. Optional --bench measures real PREFIX, APPEND, and FSCORE latencies at P=4096/16384.

Usage:
  python3 test_metal_fork_score_live.py --engine .../strata-inkling --model .../Inkling-2-Mini-SQv2-20.strata
"""
import argparse
import os
import random
import subprocess
import sys


class ServeProc:
    def __init__(self, cmd, env=None):
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.info = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                err = self.p.stderr.read()
                raise RuntimeError(f"engine exited early:\n{err}")
            line = line.strip()
            if line.startswith("INFO "):
                self.info = line
            elif line.startswith("READY "):
                self.ready = line
                break

    def cmd(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def readline(self):
        line = self.p.stdout.readline()
        if not line:
            err = self.p.stderr.read()
            raise RuntimeError(f"EOF from engine:\n{err}")
        return line.strip()

    def hello(self):
        self.cmd("HELLO")
        return self.readline()

    def prefix(self, ids):
        self.cmd("PREFIX " + ",".join(map(str, ids)))
        line = self.readline()
        if not line.startswith("PREADY "):
            raise RuntimeError(f"PREFIX failed: {line}")
        parts = line.split()
        return int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])

    def append(self, ids):
        self.cmd("APPEND " + ",".join(map(str, ids)))
        line = self.readline()
        if not line.startswith("PREADY "):
            raise RuntimeError(f"APPEND failed: {line}")
        parts = line.split()
        return int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])

    def checkpoint(self):
        self.cmd("CHECKPOINT")
        line = self.readline()
        if not line.startswith("CKPTOK "):
            raise RuntimeError(f"CHECKPOINT failed: {line}")
        return int(line.split()[1])

    def rewind(self):
        self.cmd("REWIND")
        line = self.readline()
        if not line.startswith("PREADY "):
            raise RuntimeError(f"REWIND failed: {line}")
        parts = line.split()
        return int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])

    def fscore(self, branches, targets, mode="logit", branch_lp=False):
        opts = [f"mode={mode}"]
        if branch_lp:
            opts.append("branch_lp=1")
        if targets:
            opts.append("targets=" + ",".join(map(str, targets)))
        bstr = " | ".join(",".join(map(str, b)) if b else "-" for b in branches)
        self.cmd(f"FSCORE {' '.join(opts)} -- {bstr}")
        scores = {}
        blps = {}
        while True:
            line = self.readline()
            if line.startswith("ERR "):
                raise RuntimeError(f"FSCORE failed: {line}")
            if line.startswith("FS "):
                parts = line.split()
                scores[int(parts[1])] = [float(x) for x in parts[2:]]
            elif line.startswith("FBLP "):
                parts = line.split()
                blps[int(parts[1])] = float(parts[2])
            elif line.startswith("FDONE "):
                parts = line.split()
                return scores, blps, float(parts[3])

    def close(self):
        try:
            self.cmd("QUIT")
        except Exception:
            pass
        try:
            self.p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.p.kill()


def cold_solo_ref(srv, prefix_ids, branch_ids, targets, mode="logit", branch_lp=False):
    """Reference score using unmodified single-slot prefill on prefix + branch."""
    full = list(prefix_ids) + list(branch_ids)
    # Force cold prefill by alternating a sentinel prefix of length 1 if needed,
    # or just prefilling full directly (PREFIX resets if not an extension).
    srv.prefix([1])  # reset slot 0 cleanly
    srv.prefix(full)
    scores, _, _ = srv.fscore([[]], targets, mode=mode, branch_lp=False)
    blp = 0.0
    if branch_lp and branch_ids:
        # Compute exact teacher-forced log P(branch | prefix) one token at a time via cold prefix
        srv.prefix([1])
        srv.prefix(prefix_ids)
        s0, _, _ = srv.fscore([[]], [branch_ids[0]], mode="logprob")
        blp += s0[0][0]
        for j in range(len(branch_ids) - 1):
            srv.append([branch_ids[j]])
            sj, _, _ = srv.fscore([[]], [branch_ids[j + 1]], mode="logprob")
            blp += sj[0][0]
    return scores[0], blp


def check_parity(engine, model, kv="fp16", env=None, label="default"):
    print(f"\n=== Parity check ({label}) ===")
    rng = random.Random(42)
    targets = [100, 500, 1234, 9999, 50000]

    # Use fork-slots=4 to exercise multi-wave (>4 branches) AND both splitk (M<=32) and non-splitk (M>32)
    cmd = [
        engine, "--serve", "--native", model,
        "--max-context", "8192", "--kv", kv, "--draft", "off",
        "--slot-cache-mib", "0", "--conversation-cache-gb", "0",
        "--fork-slots", "4", "--fork-max-branch", "128",
    ]
    srv = ServeProc(cmd, env=env)
    try:
        hello = srv.hello()
        print("HELLO:", hello)
        assert "fork_slots=4" in hello and "fork_max_branch=128" in hello, hello

        for plen in (200, 1200):
            prefix = [rng.randrange(100, 60000) for _ in range(plen)]
            # 6 branches: empty, 1-tok, 3-tok, 12-tok, 16-tok, 20-tok
            # Wave 1 has 4 branches (1+3+12+16 = 32 tokens -> splitk), wave 2 has 1 branch (20 tokens -> splitk)
            branches_splitk = [
                [],
                [rng.randrange(100, 60000)],
                [rng.randrange(100, 60000) for _ in range(3)],
                [rng.randrange(100, 60000) for _ in range(12)],
                [rng.randrange(100, 60000) for _ in range(16)],
                [rng.randrange(100, 60000) for _ in range(20)],
            ]
            # 4 branches x 12 tokens = 48 tokens > 32 -> non-splitk ink_relpos_sink_gqa_fork
            branches_nonsplitk = [
                [rng.randrange(100, 60000) for _ in range(12)] for _ in range(4)
            ]

            # 1) Cold solo references
            refs_logit = []
            refs_lp = []
            for br in branches_splitk:
                sc_l, _ = cold_solo_ref(srv, prefix, br, targets, mode="logit", branch_lp=False)
                sc_p, blp = cold_solo_ref(srv, prefix, br, targets, mode="logprob", branch_lp=True)
                refs_logit.append(sc_l)
                refs_lp.append((sc_p, blp))

            refs_ns = []
            for br in branches_nonsplitk:
                sc_l, _ = cold_solo_ref(srv, prefix, br, targets, mode="logit", branch_lp=False)
                refs_ns.append(sc_l)

            # 2) Forked scoring on prefix
            srv.prefix([1])
            n, reused, read, ms = srv.prefix(prefix)
            assert n == plen and reused == 0 and read == plen

            sc_l_1, _, ms1 = srv.fscore(branches_splitk, targets, mode="logit", branch_lp=False)
            sc_l_2, _, ms2 = srv.fscore(branches_splitk, targets, mode="logit", branch_lp=False)
            # Slot-0 immutability: repeated FSCORE must be exact bitwise identical
            assert sc_l_1 == sc_l_2, f"Repeated FSCORE diverged: {sc_l_1} vs {sc_l_2}"

            sc_p, blps, msp = srv.fscore(branches_splitk, targets, mode="logprob", branch_lp=True)
            sc_ns, _, ms_ns = srv.fscore(branches_nonsplitk, targets, mode="logit", branch_lp=False)

            max_logit_err = max(
                abs(sc_l_1[i][j] - refs_logit[i][j])
                for i in range(len(branches_splitk)) for j in range(len(targets))
            )
            max_lp_err = max(
                abs(sc_p[i][j] - refs_lp[i][0][j])
                for i in range(len(branches_splitk)) for j in range(len(targets))
            )
            max_blp_err = max(
                abs(blps[i] - refs_lp[i][1])
                for i in range(len(branches_splitk))
            )
            max_ns_err = max(
                abs(sc_ns[i][j] - refs_ns[i][j])
                for i in range(len(branches_nonsplitk)) for j in range(len(targets))
            )
            print(
                f"P={plen}: splitk max_logit_err={max_logit_err:.4f} max_lp_err={max_lp_err:.4f} "
                f"max_blp_err={max_blp_err:.4f} | nonsplitk max_logit_err={max_ns_err:.4f} "
                f"(ms: {ms1:.1f}/{msp:.1f}/{ms_ns:.1f})"
            )
            # Tolerance: FP16/FP8 + GEMM vs GEMV rounding across 48 layers is typically < 0.05-0.25
            assert max_logit_err < 0.5, f"logit err too high: {max_logit_err}"
            assert max_lp_err < 0.5, f"logprob err too high: {max_lp_err}"
            assert max_blp_err < 1.0, f"branch_lp err too high: {max_blp_err}"
            assert max_ns_err < 0.5, f"nonsplitk logit err too high: {max_ns_err}"

            # 3) CHECKPOINT + APPEND + FSCORE + REWIND + APPEND(delta2) + FSCORE
            ck_len = srv.checkpoint()
            assert ck_len == plen
            delta = [rng.randrange(100, 60000) for _ in range(37)]
            n2, r2, rd2, _ = srv.append(delta)
            assert n2 == plen + 37 and r2 == plen and rd2 == 37
            post_branches = [
                [rng.randrange(100, 60000)],
                [rng.randrange(100, 60000) for _ in range(5)],
            ]
            sc_after, _, _ = srv.fscore(post_branches, targets, mode="logit")

            # Rewind to checkpoint and append a different transient suffix delta2!
            rw_n, rw_r, rw_rd, rw_ms = srv.rewind()
            assert rw_n == plen and rw_r == plen and rw_rd == 0
            delta2 = [rng.randrange(100, 60000) for _ in range(23)]
            n3, r3, rd3, _ = srv.append(delta2)
            assert n3 == plen + 23 and r3 == plen and rd3 == 23
            sc_after2, _, _ = srv.fscore(post_branches, targets, mode="logit")

            for bi, br in enumerate(post_branches):
                ref_after, _ = cold_solo_ref(srv, prefix + delta, br, targets, mode="logit")
                err = max(abs(sc_after[bi][j] - ref_after[j]) for j in range(len(targets)))
                ref_after2, _ = cold_solo_ref(srv, prefix + delta2, br, targets, mode="logit")
                err2 = max(abs(sc_after2[bi][j] - ref_after2[j]) for j in range(len(targets)))
                print(
                    f"  APPEND+FSCORE P={plen}+37 br={bi}: max_logit_err={err:.4f} | "
                    f"REWIND({rw_ms:.2f}ms)+APPEND(+23): max_logit_err={err2:.4f}"
                )
                assert err < 0.5, f"APPEND+FSCORE err too high: {err}"
                assert err2 < 0.5, f"REWIND+APPEND+FSCORE err too high: {err2}"
    finally:
        srv.close()


def check_default_unchanged(engine, model):
    print("\n=== Default mode (no --fork-slots) check ===")
    cmd = [
        engine, "--serve", "--native", model,
        "--max-context", "2048", "--draft", "off",
        "--slot-cache-mib", "0", "--conversation-cache-gb", "0",
    ]
    srv = ServeProc(cmd)
    try:
        hello = srv.hello()
        print("HELLO:", hello)
        assert "fork_slots" not in hello
        srv.cmd("PREFIX 10,20,30")
        resp = srv.readline()
        print("PREFIX (disabled):", resp)
        assert resp.startswith("ERR ")
    finally:
        srv.close()


def run_bench(engine, model):
    print("\n=== Latency benchmark (M5 Max default fast mode) ===")
    rng = random.Random(123)
    targets = [100, 500, 1234, 9999]
    cmd = [
        engine, "--serve", "--native", model,
        "--max-context", "32768", "--draft", "off",
        "--slot-cache-mib", "0", "--conversation-cache-gb", "0",
        "--fork-slots", "32", "--fork-max-branch", "128",
    ]
    srv = ServeProc(cmd)
    try:
        print("HELLO:", srv.hello())
        for plen in (4096, 16384):
            prefix = [rng.randrange(100, 60000) for _ in range(plen)]
            _, _, _, p_ms = srv.prefix(prefix)
            delta = [rng.randrange(100, 60000) for _ in range(256)]
            _, _, _, a_ms = srv.append(delta)
            print(f"P={plen}: PREFIX={p_ms:.1f} ms ({plen / (p_ms / 1000):.0f} tok/s), APPEND(+256)={a_ms:.1f} ms")
            for k in (16, 32):
                for blen in (1, 16, 64):
                    branches = [[rng.randrange(100, 60000) for _ in range(blen)] for _ in range(k)]
                    # warmup + timed
                    srv.fscore(branches, targets, mode="logprob")
                    _, _, f_ms = srv.fscore(branches, targets, mode="logprob")
                    print(f"  FSCORE P={plen+256} k={k:2d} L={blen:2d} (M={k*blen:4d}): {f_ms:6.1f} ms ({f_ms / k:.2f} ms/branch)")
    finally:
        srv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    check_default_unchanged(args.engine, args.model)
    check_parity(args.engine, args.model, kv="fp16", env=None, label="FP16 KV")
    check_parity(args.engine, args.model, kv="fp8", env=None, label="FP8 KV (--kv fp8)")
    if args.bench:
        run_bench(args.engine, args.model)
    print("\nALL PASS")


if __name__ == "__main__":
    main()
