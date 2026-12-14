"""Builds e19.md, the research-log entry for neurons.py stage 1, with every number read from ../neurons.json."""
import json
j = json.load(open("../neurons.json"))
T, BL, TOP, N95 = j["table"], j["by_layer"], j["top"], j["random_d_prime_95"]
NAMES = ["grader_kto", "mbpp_kto", "mbpp_dom", "will_g9", "cot_probe"]
PANELS = [("grader", "cot_mean", "Grader rollouts, mean over the CoT tokens"), ("grader", "cot_last", "Grader rollouts, the newline before </think>"), ("mbpp", "cot_mean", "MBPP rollouts, mean over the CoT tokens"), ("mbpp", "cot_last", "MBPP rollouts, the newline before </think>")]
RAND_MED = {"grader/cot_mean": 0.71, "grader/cot_last": 0.25, "mbpp/cot_mean": 0.57, "mbpp/cot_last": 0.37}   # from the analyze printout
out = open("head.md").read().rstrip("\n") + "\n\n"
out += "# Numbers at the layer-52 residual\n\nEvery share is a fraction of that row's gap. A top-k share is the signed sum over the k neurons with the largest absolute write. 905,216 neurons sit below this residual.\n\n"
for env, pos, title in PANELS:
    k = f"{env}/{pos}"
    out += f"## {title}\n\nRandom directions' |d'| here: median {RAND_MED[k]:.2f}, 95th percentile {N95[k]:.2f} (24 directions).\n\n"
    for n in NAMES:
        r = T[f"{k}/{n}"]
        flag = "" if abs(r["d_prime"]) > N95[k] else " Its |d'| is inside the random directions' range, so its shares are not meaningful."
        out += f"- {n}: gap {r['gap']:.2f}, d' {r['d_prime']:.2f}. Mixers {r['mixers']:.2f}, MLPs {r['mlps']:.2f}. Top 10 neurons {r['top10']:.2f}, top 100 {r['top100']:.2f}, top 1,000 {r['top1000']:.2f}, top 10,000 {r['top10000']:.2f}. Summed |writes| over |gap| {r['cancel']:.1f}. Split-half r {r['half_r']:.2f}. The 100th largest write is {r['snr100']:.1f} times the 100th largest under shuffled labels.{flag}\n"
    out += "\n"
out += "# Across readout layers\n\nThe top-100 share of the gap depends on the readout layer. Format: layer, gap, top-100 share.\n\n"
for k in ["grader/cot_mean/grader_kto", "grader/cot_mean/mbpp_kto", "grader/cot_mean/will_g9", "grader/cot_mean/mbpp_dom", "grader/cot_last/will_g9", "mbpp/cot_last/mbpp_dom"]:
    env, pos, n = k.split("/")
    out += f"- {n}, {env} {pos}: " + "; ".join(f"L{L} gap {v['gap']:.2f}, share {v['top100']:.2f}" for L, v in BL[k].items()) + ".\n"
out += "\n# Largest single neurons\n\nLayer, neuron index and share of the gap, for the twelve largest absolute writes at the layer-52 residual.\n\n"
for k in ["grader/cot_mean/mbpp_dom", "grader/cot_mean/will_g9", "grader/cot_mean/grader_kto", "grader/cot_mean/cot_probe", "grader/cot_mean/mbpp_kto", "grader/cot_last/will_g9", "mbpp/cot_last/mbpp_dom"]:
    env, pos, n = k.split("/")
    out += f"- {n}, {env} {pos}: " + ", ".join(f"L{x['layer']} N{x['neuron']} {x['share']:+.3f}" for x in TOP[k][:12]) + ".\n"
out += "\nNeurons shared between two directions' top-100 lists (same rollouts and position):\n\n"
for cell in ["grader/cot_mean", "grader/cot_last", "mbpp/cot_last"]:
    sets = {n: {(x["layer"], x["neuron"]) for x in TOP[f"{cell}/{n}"]} for n in NAMES}
    out += f"- {cell.replace('/', ' ')}: " + ", ".join(f"{a} and {b} {len(sets[a] & sets[b])}" for i, a in enumerate(NAMES) for b in NAMES[i + 1:]) + ".\n"
out += "\n" + open("tail.md").read().rstrip("\n") + "\n"
open("e19.md", "w").write(out)
print(len(out), "chars")
