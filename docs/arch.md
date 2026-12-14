# Architecture

```mermaid
flowchart LR
    subgraph COMPILE["1. Compile"]
        direction TB
        ONNX["Quantized ONNX<br/>INT8 · UINT8 · W4A8"]
        COMP["LiteNPU Compiler<br/>IR · Tiling · Packing"]
        PKG(["Compiled package image<br/>Schedule · Weights · IO · HW Caps"])
        ONNX --> COMP --> PKG
    end

    subgraph PACKAGE["2. Integration & packaging"]
        direction TB
        FILE["Standalone .pkg.bin<br/>or linked / payload image"]
        ORT["Partitioned ONNX<br/>LiteNPUSubgraph node(s) with<br/>embedded package bytes"]
        ET["ExecuTorch .pte / blob<br/>ETLT-framed package bytes"]
        PKG --> FILE
        PKG -->|"per supported subgraph"| ORT
        PKG -->|"per delegated subgraph"| ET
    end

    subgraph RUNTIME["3. Runtime"]
        direction TB
        BM["Bare-Metal SoC<br/>C99 Runtime · Optional RTL Feeder"]
        LINUX["Linux (liblitenpu)<br/>RISC-V SoC · PCIe Host · Zynq/AXI"]
        ORTRT["ONNX Runtime +<br/>liblitenpu_ort.so"]
        ETRT["ExecuTorch Runtime +<br/>LiteNPU Backend"]
        MOCK["No FPGA<br/>mock:// Golden Emulator"]
    end

    subgraph HARDWARE["4. FPGA Tile Engine (LiteX SoC)"]
        direction TB
        CTRL["Control & Dispatch<br/>CSRs · CommandRing"]
        PIPE["Compute Pipeline<br/>Unpack → SIMD MAC → INT32 → Requant"]
        OPT["Optional (--features)<br/>Pointwise · Spatial 2D · Transformer · Low-Bit"]
        MEM[("2D TensorDMA<br/>On-Chip Arena · DDR / AXI RAM")]
        CTRL --> PIPE
        OPT -.-> PIPE
        PIPE <--> MEM
    end

    FILE --> BM
    FILE --> LINUX
    FILE -.-> MOCK
    ORT --> ORTRT
    ET --> ETRT

    BM <-->|"CSR · NativePort"| CTRL
    LINUX <-->|"Driver · UIO · PCIe · AXI"| CTRL
    ORTRT -.->|"supported subgraphs via liblitenpu"| CTRL
    ETRT -.->|"delegated subgraphs via liblitenpu"| CTRL

    classDef compile fill:#eef2ff,stroke:#6366f1,stroke-width:1.5px,color:#1e1b4b
    classDef pkg fill:#fff1f2,stroke:#e11d48,stroke-width:2px,color:#881337
    classDef bm fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#451a03
    classDef linux fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#064e3b
    classDef mock fill:#f3f4f6,stroke:#6b7280,stroke-width:1.5px,color:#1f2937
    classDef hw fill:#ecfeff,stroke:#0891b2,stroke-width:1.5px,color:#164e63
    classDef opt fill:#f5f3ff,stroke:#7c3aed,stroke-width:1.5px,color:#3b0764

    class ONNX,COMP compile
    class PKG pkg
    class BM bm
    class LINUX linux
    class MOCK mock
    class CTRL,PIPE,MEM hw
    class OPT opt

    style COMPILE fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
    style PACKAGE fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
    style RUNTIME fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
    style HARDWARE fill:#f8fafc,stroke:#cbd5e1,stroke-width:1px,color:#334155
```
