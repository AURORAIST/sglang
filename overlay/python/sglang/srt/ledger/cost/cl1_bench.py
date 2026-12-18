import requests
import time
import json
import argparse
import os

def audit(base_url, token):
    url = f"{base_url}/memt/audit"
    headers = {"x-memt-audit-token": token}
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    return resp.json()

def open_session(base_url, session_id):
    url = f"{base_url}/open_session"
    data = {"session_id": session_id}
    resp = requests.post(url, json=data)
    resp.raise_for_status()
    return resp.json()

def close_session(base_url, session_id):
    url = f"{base_url}/close_session"
    data = {"session_id": session_id}
    resp = requests.post(url, json=data)
    resp.raise_for_status()
    return resp.json()

def control_action(base_url, token, rank, action, session_id, **kwargs):
    url = f"{base_url}/memt/control"
    headers = {"x-memt-audit-token": token}
    envelope = {
        "rank": rank,
        "action": action,
        "session": session_id,
        **kwargs
    }
    # The control API in control.py expects the rid to contain the JSON envelope after the prefix.
    # But usually the HTTP server maps a POST body to the control request.
    # Let's check how the HTTP server handles /memt/control.
    # Actually, in SGLang, /get_internal_state is used for this.
    
    # Assuming /memt/control is a custom endpoint we might need to add or it exists.
    # If it doesn't exist, we use /get_internal_state with a specific rid.
    rid = f"memt-control-v1:{json.dumps(envelope, separators=(',', ':'))}"
    resp = requests.post(f"{base_url}/get_internal_state", json={"rid": rid})
    resp.raise_for_status()
    return resp.json()

def run_bench(base_url, token):
    results = []
    session_count = 8
    sessions = [f"session_{i}" for i in range(session_count)]
    
    try:
        print("S1: Baseline (0 Sessions)")
        baseline = audit(base_url, token)
        results.append({"step": "S1", "audit": baseline})
        ranks = baseline.get("ranks", [])
        num_ranks = len(ranks)
        print(f"Detected {num_ranks} ranks.")
        
        print("S2: Create 1 Session")
        open_session(base_url, sessions[0])
        # Continuous sampling
        for _ in range(5):
            time.sleep(0.5)
            audit(base_url, token)
        results.append({"step": "S2", "audit": audit(base_url, token)})
        
        print(f"S3: Create {session_count-1} more Sessions (Total {session_count})")
        for i in range(1, session_count):
            open_session(base_url, sessions[i])
        time.sleep(5)
        results.append({"step": "S3", "audit": audit(base_url, token)})
        
        print("S4: Evict 4 Sessions (All Ranks)")
        for i in range(4):
            for r in range(num_ranks):
                try:
                    control_action(base_url, token, r, "evict", sessions[i], migration_id=f"evict_{i}_r{r}")
                except Exception as e:
                    print(f"  Evict session {i} on rank {r} failed: {e}")
        time.sleep(5)
        s4_audit = audit(base_url, token)
        results.append({"step": "S4", "audit": s4_audit})
        
        # Verify residency on each rank
        for r in range(num_ranks):
            r_data = s4_audit["ranks"][r]
            # Handle new cost_ledger structure or old space_cost for robustness
            cost = r_data.get("cost_ledger", {}).get("space", {}) or r_data.get("space_cost", {})
            hbm = cost.get("hbm_allocated", {}).get("last_resident_bytes", 0)
            dram = cost.get("dram_allocated", {}).get("last_resident_bytes", 0)
            print(f"Rank {r} after Evict: HBM={hbm/1e6:.2f}MB, DRAM={dram/1e6:.2f}MB")
        
        print("S5: Restore 4 Sessions (All Ranks)")
        for i in range(4):
            for r in range(num_ranks):
                try:
                    control_action(base_url, token, r, "restore", sessions[i], migration_id=f"restore_{i}_r{r}")
                except Exception as e:
                    print(f"  Restore session {i} on rank {r} failed: {e}")
        time.sleep(5)
        s5_audit = audit(base_url, token)
        results.append({"step": "S5", "audit": s5_audit})
        
        print("S6: Close all Sessions")
        for s in sessions:
            close_session(base_url, s)
        time.sleep(5)
        final_audit = audit(base_url, token)
        results.append({"step": "S6", "audit": final_audit})
        
        # Final Verification
        print("\n--- CL1 Final Verification (L1/L2/L3) ---")
        for r_idx, r_data in enumerate(final_audit["ranks"]):
            ledger = r_data.get("cost_ledger", {})
            cost = ledger.get("space", {}) or r_data.get("space_cost", {})
            hbm_final = cost.get("hbm_allocated", {}).get("last_resident_bytes", 0)
            byte_s = cost.get("hbm_allocated", {}).get("byte_s", 0)
            peak = cost.get("hbm_allocated", {}).get("peak_mib", 0)
            
            # P0-3: Check Unattributed allocation
            unattributed = cost.get("pytorch_unattributed_allocated", {})
            unattrib_bytes = unattributed.get("last_resident_bytes", 0)
            
            print(f"Rank {r_idx}:")
            print(f"  Residual HBM (Resident): {hbm_final/1e6:.2f} MB")
            print(f"  Cumulative Cost (HBM): {byte_s/1e6:.2f} MB.s")
            print(f"  Peak HBM: {peak:.2f} MiB")
            print(f"  PyTorch Unattributed: {unattrib_bytes/1e6:.2f} MB")
            
            # L2: Physical Correctness Check
            # Verify if pool capacities are reported correctly
            kv_cap = r_data.get("kv_resources", {}).get("capacity_bytes", 0)
            mamba_cap = r_data.get("mamba_resources", {}).get("capacity_bytes", 0)
            print(f"  Pool Capacities: KV={kv_cap/1e6:.2f} MB, Mamba={mamba_cap/1e6:.2f} MB")
            
            # Check for leaked memory
            if hbm_final > 1e6: # More than 1MB residual
                print(f"  WARNING: Rank {r_idx} has high residual HBM! Potential leak.")
            else:
                print(f"  L3: Rank {r_idx} HBM lifecycle cleanup verified.")
            
            if unattrib_bytes > 0:
                status = r_data.get("workspace_status", "unknown")
                contains = r_data.get("unattributed_contains", [])
                print(f"  Unattributed Status: {status} (Contains: {contains})")

    finally:
        print("Cleaning up: Closing any remaining sessions...")
        for s in sessions:
            try:
                close_session(base_url, s)
            except:
                pass
    
    with open("cl1_bench_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nBenchmark results saved to cl1_bench_results.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:30000")
    parser.add_argument("--token", default=os.environ.get("MEMT_AUDIT_TOKEN", "memt-audit-secret"))
    args = parser.parse_args()
    
    run_bench(args.url, args.token)
