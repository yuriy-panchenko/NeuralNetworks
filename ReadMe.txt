# NeuralNetworks

A collection of experimental neural-network implementations in C++20. The repository explores several network architectures and training approaches, including conventional fully connected networks, spatially constrained neuron graphs, and policy/value networks intended for a checkers-playing system.

This is an experimental codebase rather than a single finished framework. The implementations differ in maturity and in how completely they support training, copying, serialization, and topology inspection.

## Main components

### CheckersFast — shared-trunk policy/value network

A compact feed-forward network intended for a checkers agent:

- Accepts a 128-element board representation and produces 896 policy logits plus one scalar value.
- Uses a shared ReLU trunk, followed by separate policy and value branches.
- Uses an identity policy output and a tanh value output.
- Accumulates gradients for both branches into the shared trunk, then applies a separate adjustment step.
- Supports configurable trunk and branch widths, topology inspection, and binary serialization.
- Tracks learning and adjustment call counts.

The default topology is a 256 → 256 → 128 shared trunk, a 64-unit value hidden layer, and the two output heads. The policy head has 896 outputs.

### CheckersNet — earlier checkers policy/value implementation

An earlier related design with a shared ReLU trunk, a linear policy head, and a ReLU/tanh value branch. It uses explicit neuron and connection objects and accumulates gradients before applying updates. Its initialization routine is commented out in the current source, so a caller cannot rely on the class being ready to use without supplying or restoring its internal structure by other means.

### Mash — spatial 3D neural graph

An experimental network that arranges neurons in a cubic grid rather than in conventional fully connected layers:

- Builds local connections between cube cells, with a maximum connection reach of three grid steps in each coordinate direction.
- Uses three input planes: original values, a simple image-gradient magnitude, and a 3×3 local average.
- Uses tanh activations and propagates errors through the graph according to its connections.
- Connects output neurons to cells on the cube's outer faces.

This design is particularly image-oriented: the encoder's neighborhood calculations are hard-coded for 28×28 inputs. Its public topology report describes only input size, cube-cell count, and output size, not the full connectivity.

### Mash2D — spatial 2D network

A second spatially constrained design. It expects square-sized layers, connects each intermediate neuron to a local neighborhood in preceding layers, and fully connects the final layer to the preceding one. It implements forward propagation and gradient-based weight updates.

### NetProxy — conventional multilayer perceptron

A more conventional fully connected MLP implementation:

- Stores layer sizes, weight matrices, biases, and per-layer activations.
- Uses sigmoid activation and backpropagation.
- Supports sample-by-sample training, topology inspection, copying through the wrapper, and stream-based weight serialization.

The wrapper implements the common `INetwork` interface.

### Turbulance — fully connected network

Another feed-forward implementation using tanh activations, explicit layer/neuron/connection objects, backpropagated deltas, and a fixed learning rate. The current build selects the `OLD_STYLE` topology path, which connects successive layers as a standard feed-forward network.

### nnet — fully connected network with parameter averaging

A further implementation using tanh activations and per-parameter accumulated updates. It also provides operations to add and average network parameters, which could support simple parameter aggregation or ensemble-style experiments. Its binary stream operators store layer/neuron weights and biases.

### Shared support

- `INetwork.h`: common interface for initialization, inference, learning, error reporting, topology, creation, copying, and stream serialization.
- `ISerialize.h`: file-stream serialization interface used by the checkers-specific implementations.
- `universal.h`: reusable matrix and layer templates with activation-function policies (ReLU, tanh, identity), gradient accumulation, and deferred parameter adjustment.
- `net_math.h`: activation functions and derivatives.

## Build

The repository contains a Visual Studio C++ static-library project:

- Solution: `NeuralNetworks.slnx`
- Project: `NeuralNetworks.vcxproj`
- Visual Studio platform toolset: v143
- Language standard: C++20
- Configurations: Debug/Release, Win32/x64

The project uses the Windows/MSVC project system. No CMake build, cross-platform build instructions, standalone examples, automated test project, or CI workflow is included in this repository.

## Important limitations and engineering notes

The implementations are exploratory and should not be treated as interchangeable, production-ready network backends.

- Serialization is incomplete in several implementations. Both `mash::net` and `mash2d::net` have empty serialization methods. `Mash2D` also returns empty objects from its `create()` and `copy()` methods.
- The `CheckersNet` initialization method is commented out. Its current interface does not provide a complete public construction path for a configured network.
- `INetwork` declares `create()` and `copy()`, but implementations vary in correctness and completeness. For example, `proxy::net::create()` constructs an empty unique pointer rather than a new network; `turbo::net` copy construction/assignment and `copy()` do not copy the learned model state.
- The `nnet` and `turbo` topology methods return empty vectors, so their topology reporting is not implemented.
- The `Mash` encoder assumes 28×28 image coordinates in its image sampling logic. It is not a general-purpose arbitrary-size input encoder.
- Several serialization formats write native binary integers and doubles without a format version, byte-order definition, robust size validation, or consistent stream-error handling. Files should be treated as implementation-specific model snapshots, not portable interchange formats.
- Training APIs generally assume correctly sized inputs and targets. Many checks are assertions, which are disabled in Release builds; malformed data can therefore lead to invalid indexing or other failures.
- The code contains multiple independent experiments with different learning conventions and incomplete lifecycle operations. They need dedicated tests and documented usage examples before being exposed behind one stable interface.
- No training datasets, benchmark results, convergence measurements, or comparative accuracy results are provided here. The repository demonstrates implementation work, not a verified level of predictive performance.

## Scope

The repository is useful as a record of hands-on experimentation with neural-network internals: forward propagation, backpropagation, activation functions, parameter initialization, gradient accumulation, model copying/averaging, spatial connectivity, and policy/value heads for game search. It is not a modern deep-learning framework and does not include GPU acceleration, tensor libraries, batching infrastructure, or a production inference/training pipeline.
