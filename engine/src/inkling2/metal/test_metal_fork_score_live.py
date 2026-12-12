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

    def checkpoint(self, ckpt_id=None):
        self.cmd("CHECKPOINT" if ckpt_id is None else f"CHECKPOINT {ckpt_id}")
        line = self.readline()
        if not line.startswith("CKPTOK "):
            raise RuntimeError(f"CHECKPOINT failed: {line}")
        return int(line.split()[1])

    def rewind(self, ckpt_id=None):
        self.cmd("REWIND" if ckpt_id is None else f"REWIND {ckpt_id}")
        line = self.readline()
        if not line.startswith("PREADY "):
            raise RuntimeError(f"REWIND failed: {line}")
        parts = line.split()
        return int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])

    def think(self, max_tokens, stop=None, temp=0.0):
        opts = [str(max_tokens)]
        if stop is not None:
            opts.append(f"stop={stop}")
        if temp > 0.0:
            opts.append(f"temp={temp}")
        self.cmd("THINK " + " ".join(opts))
        emitted = None
        while True:
            line = self.readline()
            if line.startswith("ERR "):
                raise RuntimeError(f"THINK failed: {line}")
            if line.startswith("TT "):
                raw = line[3:].strip()
                emitted = [] if raw == "-" else [int(x) for x in raw.split(",")]
            elif line.startswith("PREADY "):
                parts = line.split()
                return emitted, int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4])

    def fscore(
        self,
        branches,
        targets,
        mode="logit",
        branch_lp=False,
        think_tokens=0,
        stop=None,
        temp=0.0,
        emit_think=False,
        query=None,
    ):
        opts = [f"mode={mode}"]
        if branch_lp:
            opts.append("branch_lp=1")
        if targets:
            opts.append("targets=" + ",".join(map(str, targets)))
        if think_tokens > 0:
            opts.append(f"think_tokens={think_tokens}")
        if stop is not None:
            opts.append(f"stop={stop}")
        if temp > 0.0:
            opts.append(f"temp={temp}")
        if emit_think:
            opts.append("emit_think=1")
        if query:
            opts.append("query=" + ",".join(map(str, query)))
        bstr = " | ".join(",".join(map(str, b)) if b else "-" for b in branches)
        self.cmd(f"FSCORE {' '.join(opts)} -- {bstr}")
        scores = {}
        blps = {}
        thoughts = {}
        while True:
            line = self.readline()
            if line.startswith("ERR "):
                raise RuntimeError(f"FSCORE failed: {line}")
            if line.startswith("FT "):
                parts = line.split(None, 2)
                raw = parts[2].strip()
                thoughts[int(parts[1])] = [] if raw == "-" else [int(x) for x in raw.split(",")]
            elif line.startswith("FS "):
                parts = line.split()
                scores[int(parts[1])] = [float(x) for x in parts[2:]]
            elif line.startswith("FBLP "):
                parts = line.split()
                blps[int(parts[1])] = float(parts[2])
            elif line.startswith("FDONE "):
                parts = line.split()
                ms = float(parts[4]) if len(parts) >= 5 else float(parts[3])
                if emit_think or think_tokens > 0:
                    return scores, blps, thoughts, ms
                return scores, blps, ms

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


def check_bank_and_thinking(engine, model):
    print("\n=== Indexed checkpoint bank & bounded forked thinking parity (FP16 KV) ===")
    rng = random.Random(2026)
    targets = [4393, 982, 100, 500]  # Yes, No, plus arbitrary ids
    cmd = [
        engine, "--serve", "--native", model,
        "--max-context", "4096", "--kv", "fp16", "--draft", "off",
        "--slot-cache-mib", "0", "--conversation-cache-gb", "0",
        "--fork-slots", "4", "--fork-max-branch", "128",
    ]
    srv = ServeProc(cmd)
    try:
        hello = srv.hello()
        print("HELLO:", hello)
        assert "fork_slots=4" in hello and "fork_max_branch=128" in hello

        # 1) Indexed checkpoint bank: id=0 (primer) and id=1 (primer + problem1)
        primer = [rng.randrange(100, 60000) for _ in range(180)]
        prob1 = [rng.randrange(100, 60000) for _ in range(40)]
        tail1 = [rng.randrange(100, 60000) for _ in range(15)]
        tail2 = [rng.randrange(100, 60000) for _ in range(19)]
        prob2 = [rng.randrange(100, 60000) for _ in range(33)]
        brs = [[rng.randrange(100, 60000) for _ in range(4)], [rng.randrange(100, 60000)]]

        srv.prefix(primer)
        assert srv.checkpoint(0) == len(primer)
        srv.append(prob1)
        assert srv.checkpoint(1) == len(primer) + len(prob1)
        srv.append(tail1)
        sc_t1, _, _ = srv.fscore(brs, targets, mode="logit")

        # Rewind to id=1 and swap transient tail1 -> tail2
        rw1_n, rw1_r, rw1_rd, rw1_ms = srv.rewind(1)
        assert rw1_n == len(primer) + len(prob1) and rw1_r == rw1_n and rw1_rd == 0
        srv.append(tail2)
        sc_t2, _, _ = srv.fscore(brs, targets, mode="logit")

        # Rewind to id=0 (primer) and switch problem1 -> problem2 (invalidates id=1!)
        rw0_n, rw0_r, rw0_rd, rw0_ms = srv.rewind(0)
        assert rw0_n == len(primer) and rw0_r == len(primer) and rw0_rd == 0
        srv.append(prob2)
        sc_p2, _, _ = srv.fscore(brs, targets, mode="logit")

        # id=1 must now be invalidated because slot 0 was overwritten after len(primer)
        srv.cmd("REWIND 1")
        inv_resp = srv.readline()
        assert inv_resp.startswith("ERR REWIND:"), f"expected ERR for invalidated ckpt 1, got: {inv_resp}"

        # PREFIX(primer + prob1) should automatically reuse id=0 (primer)!
        n_auto, r_auto, rd_auto, _ = srv.prefix(primer + prob1)
        assert n_auto == len(primer) + len(prob1) and r_auto == len(primer) and rd_auto == len(prob1)

        # Verify parity against cold solo prefill for tail2 and prob2
        for bi, br in enumerate(brs):
            ref_t2, _ = cold_solo_ref(srv, primer + prob1 + tail2, br, targets, mode="logit")
            err_t2 = max(abs(sc_t2[bi][j] - ref_t2[j]) for j in range(len(targets)))
            ref_p2, _ = cold_solo_ref(srv, primer + prob2, br, targets, mode="logit")
            err_p2 = max(abs(sc_p2[bi][j] - ref_p2[j]) for j in range(len(targets)))
            print(
                f"  Bank parity br={bi}: REWIND 1({rw1_ms:.2f}ms) err={err_t2:.4f} | "
                f"REWIND 0({rw0_ms:.2f}ms) err={err_p2:.4f}"
            )
            assert err_t2 < 0.5, f"REWIND 1 parity err too high: {err_t2}"
            assert err_p2 < 0.5, f"REWIND 0 parity err too high: {err_p2}"

        # 2) Single-slot THINK parity vs cold prefill of emitted tokens
        think_prompt = [rng.randrange(100, 60000) for _ in range(120)]
        srv.prefix(think_prompt)
        emitted, t_new, t_old, t_read, t_ms = srv.think(8, temp=0.0)
        assert len(emitted) == t_read and t_old == len(think_prompt) and t_new == t_old + len(emitted)
        assert len(emitted) > 0
        sc_after_think, _, _ = srv.fscore([[]], targets, mode="logit")
        ref_think, _ = cold_solo_ref(srv, think_prompt + emitted, [], targets, mode="logit")
        err_think = max(abs(sc_after_think[0][j] - ref_think[j]) for j in range(len(targets)))
        print(f"  Single-slot THINK(8): emitted={len(emitted)} toks in {t_ms:.1f} ms, max_logit_err={err_think:.4f}")
        assert err_think < 0.5, f"THINK parity err too high: {err_think}"

        # 3) Bounded forked thinking FSCORE parity vs solo THINK + APPEND(stop/query)
        fork_prefix = [rng.randrange(100, 60000) for _ in range(150)]
        fork_branches = [
            [rng.randrange(100, 60000) for _ in range(6)],
            [rng.randrange(100, 60000) for _ in range(11)],
            [rng.randrange(100, 60000) for _ in range(3)],
        ]
        stop_tok = 200010  # <|end_message|>
        query_toks = [4393, 982]  # short fixed verdict suffix
        srv.prefix(fork_prefix)
        sc_f1, _, thoughts1, f_ms1 = srv.fscore(
            fork_branches, targets, mode="logit",
            think_tokens=8, stop=stop_tok, temp=0.0, emit_think=True, query=query_toks,
        )
        # Slot-0 immutability: repeated forked-think FSCORE must be bitwise identical
        sc_f2, _, thoughts2, _ = srv.fscore(
            fork_branches, targets, mode="logit",
            think_tokens=8, stop=stop_tok, temp=0.0, emit_think=True, query=query_toks,
        )
        assert thoughts1 == thoughts2, f"Repeated forked THINK diverged: {thoughts1} vs {thoughts2}"
        assert sc_f1 == sc_f2, f"Repeated forked FSCORE diverged: {sc_f1} vs {sc_f2}"

        # Compare each branch against:
        # (a) exact cold teacher-forced parity on fork_prefix + br + thoughts1[bi] + fin
        # (b) solo greedy THINK (checking token match; random-token ties can flip by 0.005 FP16)
        n_exact = 0
        for bi, br in enumerate(fork_branches):
            fin_fork = ([] if (thoughts1[bi] and thoughts1[bi][-1] == stop_tok) else [stop_tok]) + query_toks
            ref_tf, _ = cold_solo_ref(srv, fork_prefix + br + thoughts1[bi] + fin_fork, [], targets, mode="logit")
            tf_err = max(abs(sc_f1[bi][j] - ref_tf[j]) for j in range(len(targets)))

            srv.prefix(fork_prefix + br)
            solo_toks, _, _, _, _ = srv.think(8, stop=stop_tok, temp=0.0)
            tok_match = (thoughts1[bi] == solo_toks)
            if tok_match:
                n_exact += 1
            print(
                f"  Forked THINK(8) br={bi}: len={len(thoughts1[bi])} "
                f"exact_tok_match={tok_match} tf_max_logit_err={tf_err:.4f} (wave {f_ms1:.1f} ms)"
            )
            assert tf_err < 0.5, f"Forked THINK teacher-forced err too high br={bi}: {tf_err}"
        assert n_exact >= 2, f"Expected >=2/3 exact greedy matches, got {n_exact}"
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
    check_bank_and_thinking(args.engine, args.model)
    check_parity(args.engine, args.model, kv="fp16", env=None, label="FP16 KV")
    check_parity(args.engine, args.model, kv="fp8", env=None, label="FP8 KV (--kv fp8)")
    if args.bench:
        run_bench(args.engine, args.model)
    print("\nALL PASS")


if __name__ == "__main__":
    main()
