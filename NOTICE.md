# Attribution and scope

Basalt-Sim is an independent simulator. The proposed MIT grant for its contributors' work is in [LICENSE](LICENSE). The release candidate is pending maintainer approval.

The optional adapters in `cuda.py`, `ops.py`, `search.py`, `kernel.py` and `batch.py` recognize Basalt function names, signatures, loop bounds and small source patterns. The capture, tape, virtual session and tuning adapters describe compatible layouts and assumptions. They include no inference engine, trained weights or real captures. The arithmetic examples in [llm.cu](examples/llm.cu) are standalone examples.

- [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo, MIT. See the [original notice](licenses/Basalt.txt). The notice was checked against revision `832d3e37d1a6c12b6d908b5ef956c0a9559ba9f8`. This identifies the notice source. Compatibility with every revision is not guaranteed.
- Basalt credits [Strata](https://github.com/Niko1221/Strata). Its [MIT notice](licenses/Strata.txt) is retained for attribution.

Basalt's other bundled dependencies, model-specific encoders and chat templates are outside this distribution. Python, Hatchling, compilers, binutils, the CUDA toolkit and CUPTI are external tools with their own terms. The optional [collector source](tools/collect.cpp) includes API references. No toolkit headers, SDK binaries or vendor samples are shipped. Users must have the right to analyze any inputs they provide.
