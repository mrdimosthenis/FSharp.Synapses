# Synapses

A plug-and-play **neural networks** library written in **F#**!

- [API Reference](reference/index.html)
- [GitHub Repository](https://github.com/mrdimosthenis/FSharp.Synapses)
- [NuGet Package](https://www.nuget.org/packages/Synapses)

## Installation

```bash
dotnet add package Synapses --version 8.0.0-rc.2
```

The library targets `netstandard2.0`, so it can be used from .NET Framework,
.NET Core, and modern .NET applications.

## Quick start

```fsharp
open Synapses

let layers = [ 4; 6; 5; 3 ]
let inputValues = [ 1.0; 0.5625; 0.511111; 0.47619 ]

let neuralNetwork = NeuralNetwork.initWithSeed(1000, layers)
let prediction = NeuralNetwork.prediction(neuralNetwork, inputValues)

let learningRate = 0.5
let expectedOutput = [ 0.0; 1.0; 0.0 ]

let fitNetwork =
    NeuralNetwork.fit(
        neuralNetwork,
        learningRate,
        inputValues,
        expectedOutput
    )
```

## Public modules

| Module | Description |
| --- | --- |
| `NeuralNetwork` | Create, train, query, serialize, and draw neural networks |
| `ActivationFunction` | Sigmoid, identity, tanh, and leaky ReLU activations |
| `DataPreprocessor` | One-hot encoding and min-max normalization of datapoints |
| `Statistics` | Root-mean-square error evaluation |

Continue with the [API Reference](reference/index.html) for full function
documentation, or read the [README](https://github.com/mrdimosthenis/FSharp.Synapses#readme)
for complete examples including training loops, JSON serialization, and data
preprocessing.
