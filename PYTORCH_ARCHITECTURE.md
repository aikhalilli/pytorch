# PyTorch End-to-End Architecture

## Overview

PyTorch is organized into a 4-layer architecture with multiple subsystems handling different aspects of tensor computation, automatic differentiation, compilation, and distributed training.

---

## 1. High-Level Architecture (4 Layers)

```mermaid
graph TB
    subgraph "Layer 1: Python API"
        A[torch.*<br/>Core Tensor API]
        B[torch.nn<br/>Neural Networks]
        C[torch.optim<br/>Optimizers]
        D[torch.utils<br/>Utilities]
        E[torch.distributed<br/>Multi-GPU/Node]
        F[torch.autograd<br/>Differentiation]
    end

    subgraph "Layer 2: C++ Bindings"
        G[torch/csrc<br/>Python-C++ Bridge]
        H[pybind11<br/>Binding Layer]
        I[Autograd Engine<br/>csrc/autograd]
        J[JIT Compiler<br/>csrc/jit]
        K[Dispatcher<br/>csrc/dispatcher]
    end

    subgraph "Layer 3: Core Libraries"
        L[c10<br/>Core Abstractions]
        M[ATen<br/>Tensor Library]
        N[native_functions.yaml<br/>2000+ Ops Registry]
        O[Device Interface<br/>CPU/CUDA/Metal]
    end

    subgraph "Layer 4: Hardware Backends"
        P[CPU Kernels<br/>BLAS, MKL]
        Q[CUDA Kernels<br/>cuDNN, cuBLAS]
        R[ROCm<br/>AMD GPUs]
        S[Metal/MPS<br/>Apple Silicon]
        T[XLA<br/>TPU Support]
    end

    A --> G
    B --> G
    C --> G
    D --> G
    E --> G
    F --> G

    G --> I
    G --> J
    G --> K
    H --> G

    I --> M
    J --> M
    K --> M
    K --> L
    M --> N
    M --> O

    O --> P
    O --> Q
    O --> R
    O --> S
    O --> T
```

---

## 2. Complete Component Architecture

```mermaid
graph TB
    subgraph "Frontend: Python API"
        API[torch Module<br/>torch/__init__.py]
        NN[torch.nn<br/>Neural Network Modules]
        OPT[torch.optim<br/>Optimizers]
        AUTO[torch.autograd<br/>Function/grad]
        UTILS[torch.utils.data<br/>DataLoader]
    end

    subgraph "Compilation Pipeline"
        COMPILE[torch.compile<br/>Entry Point]
        DYNAMO[TorchDynamo<br/>torch/_dynamo<br/>Graph Capture]
        INDUCTOR[TorchInductor<br/>torch/_inductor<br/>Code Generation]
        TRITON[Triton<br/>GPU Kernel Compiler]
        AOT[AOTAutograd<br/>Ahead-of-Time<br/>Differentiation]
    end

    subgraph "JIT & TorchScript"
        SCRIPT[torch.jit.script<br/>Static Typing]
        TRACE[torch.jit.trace<br/>Execution Tracing]
        JITCOMP[JIT Compiler<br/>torch/csrc/jit]
        IRGEN[IR Generation<br/>Graph Builder]
        PASSES[Optimization Passes<br/>Fusion, DCE]
    end

    subgraph "Autograd Engine"
        GRAD[Autograd Context<br/>csrc/autograd]
        FWDHOOK[Forward Hooks]
        BWDHOOK[Backward Hooks]
        GRADTAPE[Gradient Tape<br/>DAG Construction]
        ENGINE[Backward Engine<br/>Topological Sort]
    end

    subgraph "Dispatcher & Execution"
        DISP[Dispatcher<br/>c10/core/Dispatcher]
        BOXED[Boxing/Unboxing<br/>Type Erasure]
        SELECT[Backend Selection<br/>Device/Dtype]
        FALLBACK[Fallback Handler<br/>Autograd/Autocast]
    end

    subgraph "ATen: Tensor Operations"
        TENSORCLS[Tensor Class<br/>c10/core/TensorImpl]
        STORAGE[Storage<br/>Memory Management]
        NATIVE[Native Functions<br/>2000+ Operations]
        YAML[native_functions.yaml<br/>Operation Registry]
    end

    subgraph "Distributed Training"
        DDP[DistributedDataParallel<br/>torch.nn.parallel]
        RPC[RPC Framework<br/>torch.distributed.rpc]
        COLL[Collectives<br/>all_reduce, broadcast]
        NCCL[NCCL Backend<br/>GPU Communication]
        GLOO[Gloo Backend<br/>CPU Communication]
        RDZV[Rendezvous<br/>Process Discovery]
    end

    subgraph "Quantization"
        QAT[Quantization Aware Training<br/>torch.quantization]
        QENGINE[Quantization Engines<br/>QNNPACK, FBGEMM]
        OBSERVER[Observers<br/>Statistics Collection]
        FUSE[Operator Fusion<br/>Conv+BN+ReLU]
    end

    subgraph "Mobile & Edge"
        MOBILE[PyTorch Mobile<br/>torch/csrc/jit/mobile]
        LITE[Lite Interpreter<br/>Minimal Runtime]
        BUNDLE[Model Bundling<br/>.ptl Format]
    end

    subgraph "Hardware Backends"
        CPU[CPU Kernels<br/>Native/BLAS/MKL]
        CUDA[CUDA Kernels<br/>cuDNN/cuBLAS/cuSPARSE]
        AMD[ROCm<br/>HIP Translation]
        APPLE[Metal Performance Shaders<br/>MPS Backend]
        XLA_BACK[XLA Backend<br/>TPU/Custom HW]
    end

    %% Data Flow
    API --> COMPILE
    API --> AUTO
    COMPILE --> DYNAMO
    DYNAMO --> AOT
    DYNAMO --> INDUCTOR
    INDUCTOR --> TRITON

    API --> SCRIPT
    API --> TRACE
    SCRIPT --> JITCOMP
    TRACE --> JITCOMP
    JITCOMP --> IRGEN
    IRGEN --> PASSES

    AUTO --> GRAD
    GRAD --> GRADTAPE
    GRADTAPE --> ENGINE
    ENGINE --> FWDHOOK
    ENGINE --> BWDHOOK

    API --> DISP
    PASSES --> DISP
    INDUCTOR --> DISP
    DISP --> BOXED
    BOXED --> SELECT
    SELECT --> FALLBACK

    DISP --> TENSORCLS
    TENSORCLS --> STORAGE
    TENSORCLS --> NATIVE
    NATIVE --> YAML

    NN --> DDP
    DDP --> COLL
    COLL --> NCCL
    COLL --> GLOO
    DDP --> RDZV
    API --> RPC

    NN --> QAT
    QAT --> OBSERVER
    OBSERVER --> FUSE
    FUSE --> QENGINE

    JITCOMP --> MOBILE
    MOBILE --> LITE
    LITE --> BUNDLE

    SELECT --> CPU
    SELECT --> CUDA
    SELECT --> AMD
    SELECT --> APPLE
    SELECT --> XLA_BACK
```

---

## 3. Data Flow: Tensor Operation Execution

```mermaid
sequenceDiagram
    participant User as User Code
    participant Python as Python API<br/>(torch/)
    participant Binding as C++ Bindings<br/>(torch/csrc)
    participant Autograd as Autograd Engine<br/>(csrc/autograd)
    participant Disp as Dispatcher<br/>(c10)
    participant ATen as ATen Ops<br/>(aten/)
    participant Backend as Hardware Backend<br/>(CPU/CUDA)

    User->>Python: result = torch.matmul(a, b)
    Python->>Binding: Call THPVariable_matmul
    Binding->>Autograd: Check requires_grad

    alt Requires Grad
        Autograd->>Autograd: Create AutogradMeta
        Autograd->>Autograd: Record in gradient tape
    end

    Autograd->>Disp: Dispatch matmul operation
    Disp->>Disp: Lookup dispatch key<br/>(CPU, CUDA, Autograd, etc.)
    Disp->>Disp: Select backend implementation

    Disp->>ATen: Call native::matmul
    ATen->>ATen: Parse native_functions.yaml
    ATen->>Backend: Invoke kernel<br/>(e.g., cuBLAS for CUDA)

    Backend->>Backend: Execute optimized kernel
    Backend-->>ATen: Return result tensor
    ATen-->>Disp: Return result
    Disp-->>Autograd: Return result + grad_fn
    Autograd-->>Binding: Return wrapped tensor
    Binding-->>Python: Return Python object
    Python-->>User: Return result

    Note over User,Backend: Backward Pass (if requires_grad=True)

    User->>Python: result.backward()
    Python->>Autograd: Execute backward()
    Autograd->>Autograd: Traverse gradient tape (DAG)
    Autograd->>Autograd: Topological sort

    loop For each node in reverse order
        Autograd->>Backend: Call backward kernel
        Backend->>Backend: Compute gradients
        Backend-->>Autograd: Return gradients
        Autograd->>Autograd: Accumulate gradients
    end

    Autograd-->>Python: Gradients computed
    Python-->>User: Gradients in .grad attributes
```

---

## 4. Autograd Engine Architecture

```mermaid
graph TB
    subgraph "Forward Pass"
        FWD[Forward Operation<br/>e.g., matmul(a, b)]
        RECORD[Record Function<br/>Create Node]
        NODE[Autograd Node<br/>MatmulBackward]
        EDGE[Graph Edges<br/>Input/Output]
    end

    subgraph "Gradient Tape (DAG)"
        ROOT[Root Node<br/>Final Loss]
        N1[Node: AddBackward]
        N2[Node: MulBackward]
        N3[Node: MatmulBackward]
        N4[Node: AccumulateGrad<br/>Leaf Variables]
    end

    subgraph "Backward Pass Engine"
        BACK[backward() Call]
        TOPO[Topological Sort<br/>Reverse Graph]
        EXEC[Execute Engine<br/>Process Queue]
        HOOKS[Hooks Execution<br/>Pre/Post Backward]
    end

    subgraph "Gradient Computation"
        COMPUTE[Call grad_fn<br/>Apply Chain Rule]
        ACCUM[Accumulate Gradients<br/>+= operation]
        STORE[Store in .grad<br/>Leaf Tensors]
    end

    subgraph "Memory Management"
        RETAIN[retain_graph<br/>Keep DAG]
        RELEASE[Release Nodes<br/>Free Memory]
        ANOMALY[Anomaly Detection<br/>NaN/Inf Check]
    end

    FWD --> RECORD
    RECORD --> NODE
    NODE --> EDGE
    EDGE --> ROOT

    ROOT --> N1
    N1 --> N2
    N1 --> N3
    N2 --> N4
    N3 --> N4

    BACK --> TOPO
    TOPO --> EXEC
    EXEC --> HOOKS
    HOOKS --> COMPUTE

    COMPUTE --> ACCUM
    ACCUM --> STORE

    EXEC --> RETAIN
    EXEC --> RELEASE
    EXEC --> ANOMALY
```

---

## 5. Dispatcher Architecture

```mermaid
graph TB
    subgraph "Operator Call"
        CALL[Operation Call<br/>e.g., torch.add]
        LOOKUP[Dispatcher Lookup<br/>c10::Dispatcher]
    end

    subgraph "Dispatch Keys"
        KEYS[Dispatch Key Set<br/>Ordered Priority]
        CPU_KEY[CPU Key]
        CUDA_KEY[CUDA Key]
        AUTO_KEY[Autograd Key]
        CAST_KEY[Autocast Key]
        BACKEND[BackendSelect Key]
    end

    subgraph "Kernel Registry"
        REG[Kernel Registry<br/>Per Operation]
        NATIVE[Native Kernels<br/>CPU/CUDA Impl]
        COMP[Composite Kernels<br/>Decompositions]
        META[Meta Kernels<br/>Shape Inference]
    end

    subgraph "Execution Stack"
        STACK[Dispatch Stack]
        AUTO_LAYER[Autograd Layer<br/>Wrapper]
        CAST_LAYER[Autocast Layer<br/>Type Promotion]
        IMPL_LAYER[Implementation Layer<br/>Actual Kernel]
    end

    subgraph "Fallback Handlers"
        FALLBACK[Fallback Mechanism]
        AUTO_FALL[Autograd Fallback<br/>Boxing]
        DECOMP[Decomposition Fallback<br/>Break into Primitives]
        ERROR[Error Fallback<br/>Not Implemented]
    end

    CALL --> LOOKUP
    LOOKUP --> KEYS

    KEYS --> CPU_KEY
    KEYS --> CUDA_KEY
    KEYS --> AUTO_KEY
    KEYS --> CAST_KEY
    KEYS --> BACKEND

    KEYS --> REG
    REG --> NATIVE
    REG --> COMP
    REG --> META

    LOOKUP --> STACK
    STACK --> AUTO_LAYER
    AUTO_LAYER --> CAST_LAYER
    CAST_LAYER --> IMPL_LAYER

    IMPL_LAYER --> NATIVE

    STACK --> FALLBACK
    FALLBACK --> AUTO_FALL
    FALLBACK --> DECOMP
    FALLBACK --> ERROR
```

---

## 6. torch.compile & Inductor Pipeline

```mermaid
graph TB
    subgraph "User Code"
        CODE[@torch.compile<br/>decorated function]
    end

    subgraph "TorchDynamo (Graph Capture)"
        DYNAMO[TorchDynamo<br/>torch/_dynamo]
        BYTECODE[Bytecode Analysis<br/>Python 3.11+]
        GUARDS[Guard System<br/>Shape/Type Tracking]
        GRAPH[FX Graph Creation<br/>Symbolic Tracing]
    end

    subgraph "Graph Transformations"
        DECOMP[Decomposition<br/>High-level → Primitives]
        AOT_AUTO[AOTAutograd<br/>Separate Forward/Backward]
        PARTITION[Graph Partitioning<br/>Fusible Regions]
    end

    subgraph "TorchInductor (Codegen)"
        INDUCTOR[TorchInductor<br/>torch/_inductor]
        SCHEDULE[Scheduling<br/>Fusion Analysis]
        LOWERING[Lowering<br/>IR Generation]
        CODEGEN[Code Generation]
    end

    subgraph "Backend Targets"
        TRITON[Triton GPU Kernels<br/>Python DSL]
        CPP[C++ CPU Code<br/>OpenMP]
        HALIDE[Halide<br/>Optional]
    end

    subgraph "Compilation & Caching"
        COMPILE_KERN[Kernel Compilation<br/>nvcc/gcc]
        CACHE[Kernel Cache<br/>~/.triton]
        LOAD[Dynamic Loading<br/>ctypes/CUDA Driver]
    end

    subgraph "Execution"
        EXEC[Execute Compiled<br/>Function]
        GUARD_CHECK[Guard Validation<br/>Recompile if Failed]
        FALLBACK_EAGER[Fallback to Eager<br/>if Unsupported]
    end

    CODE --> DYNAMO
    DYNAMO --> BYTECODE
    BYTECODE --> GUARDS
    GUARDS --> GRAPH

    GRAPH --> DECOMP
    DECOMP --> AOT_AUTO
    AOT_AUTO --> PARTITION

    PARTITION --> INDUCTOR
    INDUCTOR --> SCHEDULE
    SCHEDULE --> LOWERING
    LOWERING --> CODEGEN

    CODEGEN --> TRITON
    CODEGEN --> CPP
    CODEGEN --> HALIDE

    TRITON --> COMPILE_KERN
    CPP --> COMPILE_KERN
    COMPILE_KERN --> CACHE
    CACHE --> LOAD

    LOAD --> EXEC
    EXEC --> GUARD_CHECK
    GUARD_CHECK --> FALLBACK_EAGER
```

---

## 7. Distributed Training Architecture

```mermaid
graph TB
    subgraph "Distributed Initialization"
        INIT[torch.distributed.init_process_group]
        RDZV[Rendezvous<br/>Process Discovery]
        BACKEND_SEL[Backend Selection<br/>nccl/gloo/mpi]
        STORE[Shared Store<br/>TCPStore/FileStore]
    end

    subgraph "Data Parallelism"
        DDP[DistributedDataParallel<br/>torch.nn.parallel.DDP]
        REPLICATE[Model Replication<br/>Broadcast Parameters]
        BUCKET[Gradient Bucketing<br/>Reduce Overhead]
        ALLREDUCE[AllReduce Hook<br/>Gradient Averaging]
        COMM_HOOK[Communication Hooks<br/>Compression/FP16]
    end

    subgraph "Model Parallelism"
        FSDP[FullyShardedDataParallel<br/>ZeRO-style Sharding]
        SHARD[Parameter Sharding<br/>Split Across GPUs]
        PREFETCH[Prefetch<br/>Async Gathering]
        OFFLOAD[CPU Offload<br/>Large Models]
    end

    subgraph "Pipeline Parallelism"
        PIPE[torch.distributed.pipeline]
        PARTITION_MODEL[Model Partitioning<br/>By Layer]
        MICROBATCH[Microbatching<br/>GPipe Style]
        SCHEDULE[Pipeline Schedule<br/>Overlapping Compute]
    end

    subgraph "RPC Framework"
        RPC[torch.distributed.rpc]
        REMOTE_CALL[remote_method<br/>Async Execution]
        REMOTE_REF[RRef<br/>Remote Reference]
        PROFILER[RPC Profiler<br/>Trace Communication]
    end

    subgraph "Collective Operations"
        COLLS[Collectives API]
        AR[all_reduce<br/>Sum/Avg/Min/Max]
        AG[all_gather<br/>Gather Tensors]
        BROAD[broadcast<br/>Root → All]
        SCATTER[scatter<br/>Distribute Data]
        BARRIER[barrier<br/>Synchronization]
    end

    subgraph "Communication Backends"
        NCCL[NCCL Backend<br/>NVIDIA GPUs<br/>IB/NVLink]
        GLOO[Gloo Backend<br/>CPU/GPU<br/>TCP/IP]
        MPI[MPI Backend<br/>HPC Clusters]
        UCC[UCC Backend<br/>Unified Collective]
    end

    INIT --> RDZV
    RDZV --> BACKEND_SEL
    BACKEND_SEL --> STORE

    INIT --> DDP
    DDP --> REPLICATE
    REPLICATE --> BUCKET
    BUCKET --> ALLREDUCE
    ALLREDUCE --> COMM_HOOK

    INIT --> FSDP
    FSDP --> SHARD
    SHARD --> PREFETCH
    PREFETCH --> OFFLOAD

    INIT --> PIPE
    PIPE --> PARTITION_MODEL
    PARTITION_MODEL --> MICROBATCH
    MICROBATCH --> SCHEDULE

    INIT --> RPC
    RPC --> REMOTE_CALL
    REMOTE_CALL --> REMOTE_REF
    REMOTE_REF --> PROFILER

    DDP --> COLLS
    FSDP --> COLLS
    COLLS --> AR
    COLLS --> AG
    COLLS --> BROAD
    COLLS --> SCATTER
    COLLS --> BARRIER

    BACKEND_SEL --> NCCL
    BACKEND_SEL --> GLOO
    BACKEND_SEL --> MPI
    BACKEND_SEL --> UCC
```

---

## 8. JIT & TorchScript Pipeline

```mermaid
graph TB
    subgraph "TorchScript Entry"
        SCRIPT[torch.jit.script<br/>Static Analysis]
        TRACE[torch.jit.trace<br/>Execution Tracing]
        LOAD[torch.jit.load<br/>Load Saved Model]
    end

    subgraph "Frontend Compilation"
        PARSER[Python Parser<br/>AST Analysis]
        TYPE_CHECK[Type Inference<br/>TorchScript Type System]
        RESOLVER[Name Resolution<br/>Symbol Tables]
    end

    subgraph "IR Generation"
        GRAPH_BUILD[Graph Builder<br/>Build Control Flow]
        SSA[SSA Form<br/>Single Static Assignment]
        BLOCKS[Basic Blocks<br/>CFG Construction]
        VALUES[Value Tracking<br/>Tensor Shapes]
    end

    subgraph "Optimization Passes"
        INLINE[Inlining<br/>Function Calls]
        DCE[Dead Code Elimination<br/>Unused Ops]
        CSE[Common Subexpression<br/>Elimination]
        CONST_PROP[Constant Propagation<br/>Folding]
        FUSION[Operator Fusion<br/>Conv+BN+ReLU]
        DIFF[Differentiation Pass<br/>autodiff()]
    end

    subgraph "Backend Lowering"
        ONNX_EXPORT[ONNX Export<br/>Interoperability]
        MOBILE_LOWER[Mobile Lowering<br/>Lite Interpreter]
        QUANT_LOWER[Quantization Lowering<br/>Int8 Ops]
        BACKEND_LOWER[Custom Backend<br/>Delegate]
    end

    subgraph "Execution"
        INTERP[Graph Executor<br/>Interpreter Mode]
        PROF_EXEC[Profiling Executor<br/>Shape Specialization]
        SIMPLE_EXEC[Simple Executor<br/>Static Shapes]
    end

    subgraph "Serialization"
        SAVE[torch.jit.save<br/>Save to .pt]
        PICKLE[Pickle Protocol<br/>Weights]
        ZIP[ZIP Archive<br/>code/ + data/]
    end

    SCRIPT --> PARSER
    TRACE --> GRAPH_BUILD
    LOAD --> ZIP

    PARSER --> TYPE_CHECK
    TYPE_CHECK --> RESOLVER
    RESOLVER --> GRAPH_BUILD

    GRAPH_BUILD --> SSA
    SSA --> BLOCKS
    BLOCKS --> VALUES

    VALUES --> INLINE
    INLINE --> DCE
    DCE --> CSE
    CSE --> CONST_PROP
    CONST_PROP --> FUSION
    FUSION --> DIFF

    DIFF --> ONNX_EXPORT
    DIFF --> MOBILE_LOWER
    DIFF --> QUANT_LOWER
    DIFF --> BACKEND_LOWER

    BACKEND_LOWER --> INTERP
    INTERP --> PROF_EXEC
    PROF_EXEC --> SIMPLE_EXEC

    SIMPLE_EXEC --> SAVE
    SAVE --> PICKLE
    PICKLE --> ZIP
```

---

## 9. Quantization Architecture

```mermaid
graph TB
    subgraph "Quantization Modes"
        PTQ[Post-Training Quantization<br/>Static/Dynamic]
        QAT[Quantization Aware Training<br/>Fake Quantization]
        CUSTOM[Custom Quantization<br/>Mixed Precision]
    end

    subgraph "Calibration & Observers"
        OBS[Observer Modules<br/>Statistics Collection]
        MIN_MAX[MinMaxObserver<br/>Range Tracking]
        HIST[HistogramObserver<br/>Distribution]
        MOVING[MovingAverageObserver<br/>EMA]
    end

    subgraph "Quantization Config"
        QCONFIG[QConfig<br/>Activation/Weight]
        QSCHEME[Quantization Scheme<br/>per_tensor/per_channel]
        DTYPE[Target dtype<br/>qint8/quint8]
    end

    subgraph "Model Preparation"
        FUSE[Operator Fusion<br/>Conv+BN+ReLU]
        INSERT[Insert Observers<br/>QuantStub/DeQuantStub]
        PREPARE[prepare()<br/>Attach Observers]
    end

    subgraph "Calibration Phase"
        CALIB[Calibration Loop<br/>Forward Pass]
        COLLECT[Collect Statistics<br/>Min/Max/Histogram]
        COMPUTE[Compute Scale/ZeroPoint<br/>Q = round(X/scale + zero)]
    end

    subgraph "Conversion"
        CONVERT[convert()<br/>Quantized Model]
        REPLACE[Replace Ops<br/>FP32 → INT8]
        WEIGHT_PACK[Pack Weights<br/>Optimized Layout]
    end

    subgraph "Quantization Engines"
        FBGEMM[FBGEMM<br/>x86 CPU<br/>VNNI/AVX512]
        QNNPACK[QNNPACK<br/>ARM CPUs<br/>Mobile]
        ONEDNN[OneDNN<br/>Intel CPUs/GPUs]
        CUDNN_Q[cuDNN Quantization<br/>NVIDIA GPUs]
    end

    subgraph "Quantized Operations"
        QOPS[Quantized Operators<br/>torch.ops.quantized.*]
        QCONV[Quantized Conv2d<br/>INT8 GEMM]
        QLINEAR[Quantized Linear<br/>INT8 GEMM]
        QRELU[Quantized ReLU<br/>Fused]
    end

    PTQ --> OBS
    QAT --> OBS
    CUSTOM --> OBS

    OBS --> MIN_MAX
    OBS --> HIST
    OBS --> MOVING

    QCONFIG --> QSCHEME
    QSCHEME --> DTYPE

    PTQ --> FUSE
    QAT --> FUSE
    FUSE --> INSERT
    INSERT --> PREPARE

    PREPARE --> CALIB
    CALIB --> COLLECT
    COLLECT --> COMPUTE

    COMPUTE --> CONVERT
    CONVERT --> REPLACE
    REPLACE --> WEIGHT_PACK

    WEIGHT_PACK --> FBGEMM
    WEIGHT_PACK --> QNNPACK
    WEIGHT_PACK --> ONEDNN
    WEIGHT_PACK --> CUDNN_Q

    REPLACE --> QOPS
    QOPS --> QCONV
    QOPS --> QLINEAR
    QOPS --> QRELU
```

---

## 10. Mobile & Edge Deployment

```mermaid
graph TB
    subgraph "Model Export"
        TRAIN[Trained Model<br/>torch.nn.Module]
        SCRIPT_MOB[torch.jit.script<br/>TorchScript]
        TRACE_MOB[torch.jit.trace<br/>Example Input]
        OPTIMIZE[optimize_for_mobile()<br/>Mobile-Specific]
    end

    subgraph "Mobile Optimizations"
        FUSE_MOB[Operator Fusion<br/>Reduce Overhead]
        QUANT_MOB[Quantization<br/>INT8/FP16]
        PRUNE[Model Pruning<br/>Weight Sparsity]
        SHAPE_SPEC[Shape Specialization<br/>Static Sizes]
    end

    subgraph "Lite Interpreter"
        LITE[Lite Interpreter<br/>torch/csrc/jit/mobile]
        MINIMAL[Minimal Runtime<br/>No Python]
        FLATBUF[FlatBuffer Format<br/>Low Overhead]
        BYTECODE[Bytecode Execution<br/>Compact]
    end

    subgraph "Model Packaging"
        BUNDLE[Model Bundle<br/>.ptl Format]
        ASSETS[Assets/Resources<br/>Vocab, Config]
        ZIP_MOB[ZIP Archive<br/>Efficient Storage]
    end

    subgraph "Platform Integration"
        IOS[iOS Integration<br/>CocoaPods/SPM]
        ANDROID[Android Integration<br/>AAR/Gradle]
        OBJC[Objective-C++ API<br/>torch::jit::mobile]
        JAVA[Java/Kotlin API<br/>org.pytorch]
    end

    subgraph "Execution"
        LOAD_MOB[Load Model<br/>_load_for_mobile()]
        FORWARD_MOB[Forward Pass<br/>Inference Only]
        TENSORS[Tensor Conversion<br/>Native ↔ PyTorch]
    end

    subgraph "Performance"
        NNAPI[NNAPI Delegate<br/>Android Accelerators]
        COREML[CoreML Delegate<br/>Apple Neural Engine]
        XNNPACK[XNNPACK<br/>Optimized CPU Ops]
        METAL_MOB[Metal Backend<br/>GPU Acceleration]
    end

    TRAIN --> SCRIPT_MOB
    TRAIN --> TRACE_MOB
    SCRIPT_MOB --> OPTIMIZE
    TRACE_MOB --> OPTIMIZE

    OPTIMIZE --> FUSE_MOB
    OPTIMIZE --> QUANT_MOB
    OPTIMIZE --> PRUNE
    OPTIMIZE --> SHAPE_SPEC

    SHAPE_SPEC --> LITE
    LITE --> MINIMAL
    LITE --> FLATBUF
    LITE --> BYTECODE

    LITE --> BUNDLE
    BUNDLE --> ASSETS
    BUNDLE --> ZIP_MOB

    ZIP_MOB --> IOS
    ZIP_MOB --> ANDROID
    IOS --> OBJC
    ANDROID --> JAVA

    OBJC --> LOAD_MOB
    JAVA --> LOAD_MOB
    LOAD_MOB --> FORWARD_MOB
    FORWARD_MOB --> TENSORS

    FORWARD_MOB --> NNAPI
    FORWARD_MOB --> COREML
    FORWARD_MOB --> XNNPACK
    FORWARD_MOB --> METAL_MOB
```

---

## 11. Core C++ Libraries Detail

```mermaid
graph TB
    subgraph "c10 (Core Library)"
        C10_CORE[c10/core/<br/>Fundamental Types]
        TENSOR_IMPL[TensorImpl<br/>Storage + Metadata]
        STORAGE_IMPL[StorageImpl<br/>Data Pointer]
        DEVICE[Device<br/>CPU/CUDA/MPS]
        DTYPE[ScalarType<br/>Float32/Int64/etc]
        LAYOUT[Layout<br/>Strided/Sparse]
        ALLOCATOR[Allocator<br/>Memory Management]
        DISPATCH_KEY[DispatchKey<br/>Backend Selection]
    end

    subgraph "ATen (Tensor Library)"
        ATEN_CORE[aten/src/ATen/<br/>Tensor Operations]
        TENSOR_CLASS[Tensor Class<br/>Public API]
        NATIVE_DIR[native/<br/>Operation Impls]
        NATIVE_YAML[native_functions.yaml<br/>Op Registry]
        CODEGEN[Code Generation<br/>gen.py Scripts]
        CPU_DIR[native/cpu/<br/>CPU Kernels]
        CUDA_DIR[native/cuda/<br/>CUDA Kernels]
    end

    subgraph "Native Functions Registry"
        YAML_FUNC[2000+ Functions<br/>Declarations]
        DISPATCHER_REG[Dispatcher Registration<br/>Auto-Generated]
        BACKEND_IMPL[Backend Implementations<br/>CPU/CUDA/MPS]
        DECOMP_REG[Decompositions<br/>High → Low Level]
    end

    subgraph "Operator Implementations"
        POINTWISE[Pointwise Ops<br/>add, mul, sin]
        REDUCE[Reduction Ops<br/>sum, mean, max]
        LINALG[Linear Algebra<br/>matmul, svd, eig]
        CONV[Convolutions<br/>conv2d, conv3d]
        POOL[Pooling<br/>max_pool, avg_pool]
        NORM[Normalization<br/>batch_norm, layer_norm]
    end

    subgraph "Memory Management"
        CACHING[Caching Allocator<br/>GPU Memory Pool]
        ARENA[Memory Arena<br/>Bump Allocation]
        REFCOUNT[Reference Counting<br/>Shared Ownership]
        CUDAMEM[CUDA Memory<br/>cudaMalloc Pool]
    end

    C10_CORE --> TENSOR_IMPL
    TENSOR_IMPL --> STORAGE_IMPL
    STORAGE_IMPL --> ALLOCATOR
    TENSOR_IMPL --> DEVICE
    TENSOR_IMPL --> DTYPE
    TENSOR_IMPL --> LAYOUT
    C10_CORE --> DISPATCH_KEY

    ATEN_CORE --> TENSOR_CLASS
    TENSOR_CLASS --> TENSOR_IMPL
    ATEN_CORE --> NATIVE_DIR
    NATIVE_DIR --> NATIVE_YAML
    NATIVE_YAML --> CODEGEN
    NATIVE_DIR --> CPU_DIR
    NATIVE_DIR --> CUDA_DIR

    NATIVE_YAML --> YAML_FUNC
    YAML_FUNC --> DISPATCHER_REG
    DISPATCHER_REG --> BACKEND_IMPL
    BACKEND_IMPL --> DECOMP_REG

    BACKEND_IMPL --> POINTWISE
    BACKEND_IMPL --> REDUCE
    BACKEND_IMPL --> LINALG
    BACKEND_IMPL --> CONV
    BACKEND_IMPL --> POOL
    BACKEND_IMPL --> NORM

    ALLOCATOR --> CACHING
    ALLOCATOR --> ARENA
    ALLOCATOR --> REFCOUNT
    CACHING --> CUDAMEM
```

---

## 12. Build System & Integration

```mermaid
graph TB
    subgraph "Build Configuration"
        SETUP[setup.py<br/>Main Entry]
        CMAKE[CMakeLists.txt<br/>C++ Build]
        CONFIG[torch/utils/cpp_extension.py<br/>Extension API]
        ENV[Environment Variables<br/>USE_CUDA, BUILD_TYPE]
    end

    subgraph "Code Generation"
        YAML_READ[Parse native_functions.yaml<br/>Operation Definitions]
        GEN_PY[torchgen/<br/>Code Generators]
        GEN_DISP[Generate Dispatcher<br/>Registration]
        GEN_WRAPPERS[Generate Python Wrappers<br/>THPVariable_*]
        GEN_HEADERS[Generate Headers<br/>Functions.h, Operators.h]
    end

    subgraph "C++ Compilation"
        COMPILE_C10[Build c10<br/>Core Library]
        COMPILE_ATEN[Build ATen<br/>Tensor Ops]
        COMPILE_CSRC[Build torch/csrc<br/>Python Bindings]
        COMPILE_CUDA[Build CUDA Code<br/>nvcc Compiler]
    end

    subgraph "Python Bindings"
        PYBIND[pybind11<br/>C++/Python Bridge]
        INIT_PY[torch/__init__.py<br/>Import Extensions]
        SO_FILES[Shared Libraries<br/>_C.so, _CUDA.so]
        STUB_GEN[Generate Type Stubs<br/>torch.pyi]
    end

    subgraph "Third-Party Dependencies"
        EIGEN[Eigen<br/>Linear Algebra]
        FBGEMM_DEP[FBGEMM<br/>Quantization]
        NNPACK_DEP[NNPACK<br/>Mobile]
        CUDNN[cuDNN<br/>GPU Ops]
        NCCL_DEP[NCCL<br/>Multi-GPU]
        GLOO_DEP[Gloo<br/>Distributed]
    end

    subgraph "Installation"
        WHEEL[Build Wheel<br/>.whl Package]
        INSTALL[pip install<br/>Site-Packages]
        VERIFY[Import Test<br/>torch._C]
    end

    SETUP --> CMAKE
    SETUP --> CONFIG
    SETUP --> ENV

    CMAKE --> YAML_READ
    YAML_READ --> GEN_PY
    GEN_PY --> GEN_DISP
    GEN_PY --> GEN_WRAPPERS
    GEN_PY --> GEN_HEADERS

    GEN_HEADERS --> COMPILE_C10
    COMPILE_C10 --> COMPILE_ATEN
    COMPILE_ATEN --> COMPILE_CSRC
    CMAKE --> COMPILE_CUDA

    COMPILE_CSRC --> PYBIND
    PYBIND --> SO_FILES
    SO_FILES --> INIT_PY
    INIT_PY --> STUB_GEN

    CMAKE --> EIGEN
    CMAKE --> FBGEMM_DEP
    CMAKE --> NNPACK_DEP
    CMAKE --> CUDNN
    CMAKE --> NCCL_DEP
    CMAKE --> GLOO_DEP

    SO_FILES --> WHEEL
    WHEEL --> INSTALL
    INSTALL --> VERIFY
```

---

## 13. Key File Locations

### Python API Layer
- `/home/user/pytorch/torch/__init__.py` - Main entry point
- `/home/user/pytorch/torch/nn/` - Neural network modules
- `/home/user/pytorch/torch/optim/` - Optimizers
- `/home/user/pytorch/torch/autograd/` - Python autograd API
- `/home/user/pytorch/torch/utils/data/` - DataLoader and datasets

### Compilation Pipeline
- `/home/user/pytorch/torch/_dynamo/` - TorchDynamo (graph capture)
- `/home/user/pytorch/torch/_inductor/` - TorchInductor (code generation)
- `/home/user/pytorch/torch/compiler/` - Compiler API

### JIT & TorchScript
- `/home/user/pytorch/torch/csrc/jit/` - JIT compiler implementation
- `/home/user/pytorch/torch/jit/__init__.py` - Python JIT API

### Autograd Engine
- `/home/user/pytorch/torch/csrc/autograd/` - C++ autograd engine
- `/home/user/pytorch/torch/csrc/autograd/engine.cpp` - Backward pass execution

### Dispatcher
- `/home/user/pytorch/c10/core/Dispatcher.h` - Dispatcher interface
- `/home/user/pytorch/c10/core/DispatchKey.h` - Dispatch key definitions

### ATen & Operators
- `/home/user/pytorch/aten/src/ATen/native/native_functions.yaml` - 2000+ operation definitions
- `/home/user/pytorch/aten/src/ATen/core/Tensor.h` - Tensor class
- `/home/user/pytorch/aten/src/ATen/native/` - Native operation implementations
- `/home/user/pytorch/aten/src/ATen/native/cpu/` - CPU kernels
- `/home/user/pytorch/aten/src/ATen/native/cuda/` - CUDA kernels

### Core Library (c10)
- `/home/user/pytorch/c10/core/TensorImpl.h` - Tensor implementation
- `/home/user/pytorch/c10/core/Storage.h` - Storage abstraction
- `/home/user/pytorch/c10/core/Device.h` - Device abstraction
- `/home/user/pytorch/c10/core/ScalarType.h` - Data types

### Distributed
- `/home/user/pytorch/torch/distributed/` - Distributed training
- `/home/user/pytorch/torch/nn/parallel/distributed.py` - DistributedDataParallel
- `/home/user/pytorch/torch/csrc/distributed/` - C++ distributed backend

### Quantization
- `/home/user/pytorch/torch/quantization/` - Quantization API
- `/home/user/pytorch/aten/src/ATen/native/quantized/` - Quantized operators

### Mobile
- `/home/user/pytorch/torch/csrc/jit/mobile/` - Mobile interpreter

### Build System
- `/home/user/pytorch/setup.py` - Python build script
- `/home/user/pytorch/CMakeLists.txt` - CMake configuration
- `/home/user/pytorch/torchgen/` - Code generators

---

## 14. Design Principles

### 1. Layered Architecture
- **Separation of Concerns**: Python API, C++ bindings, core libraries, backends
- **Abstraction**: Device-agnostic operations, dispatch to specific implementations

### 2. Extensibility
- **Custom Operators**: Users can register new operations
- **Custom Backends**: Plugin architecture for new hardware
- **Hooks**: Inject custom logic into forward/backward passes

### 3. Performance Optimization
- **Lazy Execution**: Graph compilation with torch.compile
- **Kernel Fusion**: Combine operations to reduce memory traffic
- **Memory Caching**: GPU memory pool to avoid allocation overhead
- **Asynchronous Execution**: CUDA streams for parallelism

### 4. Developer Productivity
- **Pythonic API**: Natural, NumPy-like interface
- **Dynamic Graphs**: Eager execution by default
- **Debugging**: Standard Python debugging tools work
- **Gradual Optimization**: Profile, compile critical paths

### 5. Production Deployment
- **TorchScript**: Serialize models without Python dependency
- **Quantization**: Reduce model size and inference time
- **Mobile Support**: Lightweight runtime for edge devices
- **ONNX Export**: Interoperability with other frameworks

---

## Summary

PyTorch's architecture is built on these key principles:

1. **4-Layer Design**: Python API → C++ Bindings → Core Libraries → Hardware Backends
2. **Operator Dispatch System**: Flexible routing to backend implementations
3. **Automatic Differentiation**: Tape-based autograd with computational graph
4. **Multiple Compilation Paths**: torch.compile (Dynamo+Inductor), JIT, TorchScript
5. **Distributed Training**: DDP, FSDP, RPC, and collective operations
6. **Optimization Stack**: Quantization, pruning, kernel fusion
7. **Deployment Options**: Mobile, embedded, server, edge devices
8. **Extensibility**: Custom operators, backends, and transformations

The architecture enables PyTorch to be:
- **Fast**: Optimized C++/CUDA kernels with compilation
- **Flexible**: Dynamic execution with gradual optimization
- **Scalable**: Distributed training across thousands of GPUs
- **Portable**: Deploy from data center to mobile device
- **Developer-friendly**: Pythonic API with debugging support
