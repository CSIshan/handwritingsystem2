from p4_inference.engine import InferenceEngine
from p4_inference.preview import preview_words

eng = InferenceEngine.load("../dataset/model/checkpoint_best.pt", device_str="cuda")
words = "the quick brown fox jumps over the lazy dog".split()
for t in (0.4, 0.7, 1.0):
    out = preview_words(
        eng, words, f"../dataset/model/test_t{int(t*10)}.svg", temperature=t
    )
    print("Saved:", out)
