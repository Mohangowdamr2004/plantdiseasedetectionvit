"""One-off patch: wraps the epoch loop of train_rw.py in try/except/finally (clean shutdown, failure recorded in training_summary.json, checkpoint SHA-256, memory log, loss curves)."""
from pathlib import Path

p = Path("ml/realworld/train_rw.py")
s = p.read_text(encoding="utf-8")
a = s.index("    history, best, stale = [], {")
b = s.index('\n\nif __name__ == "__main__":')
loop = s[a:b]
head, body = loop.split("    stop = \"all epochs completed\"\n", 1)
body_loop, _tail = body.split("    json.dump({\"run_name\"", 1)
# indent the epoch loop by 4 spaces inside try:
body_loop = "".join(("    " + ln if ln.strip() else ln) for ln in body_loop.splitlines(True))
body_loop = body_loop.replace("                logger.info(\"epoch %d batch %d/%d loss %.4f acc %.4f %.1f img/s\", epoch, i, len(tl), run_loss / seen, correct / seen, seen / (time.perf_counter() - t0))",
                              "                logger.info(\"epoch %d batch %d/%d loss %.4f acc %.4f %.1f img/s | VRAM peak %d MiB | free RAM %.2f GB\", epoch, i, len(tl), run_loss / seen, correct / seen,\n                            seen / (time.perf_counter() - t0), torch.cuda.max_memory_allocated() // 2**20 if device.type == \"cuda\" else 0, free_ram_gb())")
body_loop = body_loop.replace('"val_lab_acc": v_lab["acc"], "seconds": time.perf_counter() - t0}',
                              '"val_lab_acc": v_lab["acc"], "seconds": time.perf_counter() - t0, "vram_peak_mib": torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else 0}')
new = head + '''    stop = "all epochs completed"
    status = "completed"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
''' + body_loop + '''    except KeyboardInterrupt:
        status, stop = "interrupted", "interrupted by the user (best checkpoint so far is kept)"
        logger.error(stop)
    except Exception as exc:  # noqa: BLE001 - recorded, then re-raised: a failure is never silent
        status, stop = "failed", f"{type(exc).__name__}: {str(exc)[:400]}"
        logger.exception("training failed")
        raise
    finally:
        sha = None
        ck = (out / "best" / "model.safetensors") if args.arch == "vit" else (out / "best.pt")
        if ck.exists():
            import hashlib
            h = hashlib.sha256()
            with open(ck, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            sha = h.hexdigest()
        json.dump({"run_name": args.run_name, "arch": args.arch, "init": args.init, "status": status, "best": best, "epochs_completed": len(history), "stop_reason": stop,
                   "test_split_used": False, "wall_clock_seconds": time.perf_counter() - t_run, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                   "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else None, "best_checkpoint": str(ck.relative_to(PROJECT_ROOT)) if ck.exists() else None,
                   "best_checkpoint_sha256": sha, "torch": torch.__version__, "args": vars(args)}, open(out / "training_summary.json", "w"), indent=2)
        if history:
            plot_curves(history, out / "training_curves.png")
        del tl, vl_rw, vl_lab                       # stops the DataLoader worker processes
        if device.type == "cuda":
            torch.cuda.empty_cache()
    logger.info("done (%s): %s", status, best)'''
s = s[:a] + new + s[b:]
p.write_text(s, encoding="utf-8")
print("patched")
