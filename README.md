# Synapses

A plug-and-play **neural networks** library written in **F#**!

[![NuGet](https://img.shields.io/nuget/v/Synapses.svg)](https://www.nuget.org/packages/Synapses)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg)](https://mrdimosthenis.github.io/FSharp.Synapses/)
[![GitHub](https://img.shields.io/badge/source-GitHub-181717.svg)](https://github.com/mrdimosthenis/FSharp.Synapses)

API documentation: <https://mrdimosthenis.github.io/FSharp.Synapses/>

## Installation

```bash
dotnet add package Synapses --version 8.0.0-rc.2
```

The library targets `netstandard2.0`, so it can be used from .NET Framework,
.NET Core, and modern .NET applications.

## Neural Network

### Create a neural network

Open `Synapses`, call `NeuralNetwork.initWithSeed`, and provide the size of each
_layer_.

```fsharp
open Synapses

let layers = [ 4; 6; 5; 3 ]
let inputValues = [ 1.0; 0.5625; 0.511111; 0.47619 ]
let neuralNetwork = NeuralNetwork.initWithSeed(1000, layers)
```

`neuralNetwork` has 4 layers. The first layer has 4 input nodes and the last
layer has 3 output nodes. There are 2 hidden layers with 6 and 5 neurons
respectively.

`NeuralNetwork.init layers` creates a randomly initialized network with sigmoid
activation functions. `NeuralNetwork.initWithSeed(seed, layers)` is
deterministic and useful for tests and reproducible experiments.

### Get a prediction

```fsharp
let prediction =
    NeuralNetwork.prediction(neuralNetwork, inputValues)
```

`prediction` should be something like `[ 0.8296; 0.6996; 0.4541 ]`.

The lengths of `inputValues` and `prediction` equal the sizes of the input and
output layers respectively. A size mismatch raises `SizeNotMatch`.

### Get the errors

`NeuralNetwork.errors` back-propagates the error for an observation without
changing the network:

```fsharp
let learningRate = 0.5
let expectedOutput = [ 0.0; 1.0; 0.0 ]

let errors =
    NeuralNetwork.errors(
        neuralNetwork,
        learningRate,
        inputValues,
        expectedOutput
    )
```

### Fit network

```fsharp
let fitNetwork =
    NeuralNetwork.fit(
        neuralNetwork,
        learningRate,
        inputValues,
        expectedOutput
    )
```

`fitNetwork` is a new neural network trained with a single observation. Networks
are immutable; the original network is not modified.

### Parallel operations

For networks with large layers, use the parallel counterparts of `prediction`,
`errors`, and `fit`:

```fsharp
let parallelPrediction =
    NeuralNetwork.parPrediction(neuralNetwork, inputValues)

let parallelErrors =
    NeuralNetwork.parErrors(neuralNetwork, learningRate, inputValues, expectedOutput)

let parallelFitNetwork =
    NeuralNetwork.parFit(neuralNetwork, learningRate, inputValues, expectedOutput)
```

For small networks, the serial versions are usually faster.

> **Performance note:** Parallel operations allocate many short-lived objects.
> For allocation-heavy workloads, enable server garbage collection in your
> application project so parallel operations can benefit more from it:
>
> ```xml
> <PropertyGroup>
>     <ServerGarbageCollection>true</ServerGarbageCollection>
> </PropertyGroup>
> ```

To train a neural network, fit with multiple observations, for example by
folding over a dataset:

```fsharp
let dataset =
    [ ([ 1.0; 0.5625; 0.511111; 0.47619 ], [ 0.0; 1.0; 0.0 ])
      ([ 0.2; 0.4; 0.6; 0.8 ], [ 1.0; 0.0; 0.0 ])
      ([ 0.8; 0.6; 0.4; 0.2 ], [ 0.0; 0.0; 1.0 ]) ]

let trainedNetwork =
    dataset
    |> List.fold (fun current (inputValues, expectedOutput) ->
        NeuralNetwork.fit(current, 0.1, inputValues, expectedOutput)
    ) neuralNetwork
```

### Create a customized neural network

The activation function of the neurons created with `NeuralNetwork.init` is
sigmoid. To customize the activation functions and weight distribution, call
`NeuralNetwork.customizedInit`.

```fsharp
open Synapses
open System

let activationF (layerIndex: int) : ActivationFunction =
    match layerIndex with
    | 0 -> ActivationFunction.sigmoid
    | 1 -> ActivationFunction.tanh
    | 2 -> ActivationFunction.leakyReLU
    | _ -> ActivationFunction.identity

let rnd = Random(1000)

let weightInitF (_layerIndex: int) : float =
    1.0 - 2.0 * rnd.NextDouble()

let customizedNetwork =
    NeuralNetwork.customizedInit(
        layers,
        activationF,
        weightInitF
    )
```

Available activation functions are `ActivationFunction.sigmoid`,
`ActivationFunction.identity`, `ActivationFunction.tanh`, and
`ActivationFunction.leakyReLU`.

## Visualization

Call `NeuralNetwork.toSvg` to take a brief look at the network's _SVG drawing_.

![Network Drawing](https://github.com/mrdimosthenis/FSharp.Synapses/blob/master/network-drawing.png?raw=true)

The color of each neuron depends on its _activation function_ while the
transparency of the synapses depends on their _weight_.

```fsharp
let svg = NeuralNetwork.toSvg customizedNetwork
```

## Save and load a neural network

JSON instances are **compatible across platforms**. A network can be generated,
trained and saved in another Synapses implementation and loaded in F#.

### toJson

Call `NeuralNetwork.toJson` on a neural network to get a JSON string
representation of it. Save `json` in the file system or insert it into a
database table.

```fsharp
let json = NeuralNetwork.toJson customizedNetwork
```

### ofJson

```fsharp
let loadedNetwork = NeuralNetwork.ofJson json
```

`NeuralNetwork.ofJson` turns a JSON string into a neural network.

## Encoding and decoding

_One hot encoding_ turns discrete attributes into lists of `0.0` and `1.0`.
_Minmax normalization_ scales continuous attributes into values between `0.0`
and `1.0`. Use `DataPreprocessor` for datapoint encoding and decoding.

The first parameter of `DataPreprocessor.init` is a list of tuples
_(attributeName, discreteOrNot)_.

```fsharp
let setosaDatapoint =
    Map.ofList
        [ ("petal_length", "1.5")
          ("petal_width", "0.1")
          ("sepal_length", "4.9")
          ("sepal_width", "3.1")
          ("species", "setosa") ]

let versicolorDatapoint =
    Map.ofList
        [ ("petal_length", "3.8")
          ("petal_width", "1.1")
          ("sepal_length", "5.5")
          ("sepal_width", "2.4")
          ("species", "versicolor") ]

let virginicaDatapoint =
    Map.ofList
        [ ("petal_length", "6.0")
          ("petal_width", "2.2")
          ("sepal_length", "5.0")
          ("sepal_width", "1.5")
          ("species", "virginica") ]

let dataset =
    [ setosaDatapoint
      versicolorDatapoint
      virginicaDatapoint ]

let dataPreprocessor =
    DataPreprocessor.init(
        [ ("petal_length", false)
          ("petal_width", false)
          ("sepal_length", false)
          ("sepal_width", false)
          ("species", true) ],
        dataset
    )

let encodedDatapoints =
    dataset
    |> Seq.map (fun datapoint ->
        DataPreprocessor.encodedDatapoint(dataPreprocessor, datapoint)
    )
```

`encodedDatapoints` is:

```json
[ [ 0.0     , 0.0     , 0.0     , 1.0     , 0.0, 0.0, 1.0 ],
  [ 0.511111, 0.476190, 1.0     , 0.562500, 0.0, 1.0, 0.0 ],
  [ 1.0     , 1.0     , 0.166667, 0.0     , 1.0, 0.0, 0.0 ] ]
```

Decode an encoded datapoint back to its string-valued map:

```fsharp
let encoded = DataPreprocessor.encodedDatapoint(dataPreprocessor, setosaDatapoint)
let decoded = DataPreprocessor.decodedDatapoint(dataPreprocessor, encoded)
```

The attribute order in the encoded list follows the order passed to
`DataPreprocessor.init`. Discrete values are discovered from the dataset and
preserved in the serialized JSON. Pass a `seq` of datapoints as the second
argument; the sequence is consumed once to compute one-hot values and min/max
ranges.

Save and load the preprocessor by calling `DataPreprocessor.toJson` and
`DataPreprocessor.ofJson`.

## Evaluation

To evaluate a neural network, call `Statistics.rootMeanSquareError` and provide
the expected and predicted values.

```fsharp
let expectedWithOutputValues =
    [ ([ 0.0; 0.0; 1.0 ], [ 0.0; 0.0; 1.0 ])
      ([ 0.0; 0.0; 1.0 ], [ 0.0; 1.0; 1.0 ]) ]

let rmse =
    Statistics.rootMeanSquareError expectedWithOutputValues
```

## Development

The library targets .NET Standard 2.0 and the test project targets .NET 10.

```bash
dotnet test FSharp.Synapses.sln
dotnet pack Synapses/Synapses.fsproj --configuration Release
```

The SDK version is pinned in `global.json` and `.tool-versions`.
