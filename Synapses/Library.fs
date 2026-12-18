namespace Synapses

open FSharpx.Collections
open Synapses.Model
open Synapses.Model.NetElems
open Synapses.Model.Encoding

/// <summary>
/// An activation function that can be assigned to neurons.
/// </summary>
type ActivationFunction = Activation.Function

/// <summary>
/// Raised when the number of input values or expected output values does not
/// match the corresponding network layer size.
/// </summary>
exception SizeNotMatch of string

/// <summary>
/// Activation functions that can be applied by neurons.
/// </summary>
module ActivationFunction =

    /// <summary>
    /// Sigmoid activation function, mapping any real input to a value between
    /// 0.0 and 1.0.
    /// </summary>
    /// <remarks>
    /// This is the default activation function used by <c>NeuralNetwork.init</c>
    /// and <c>NeuralNetwork.initWithSeed</c>.
    /// </remarks>
    let sigmoid: ActivationFunction =
            Activation.sigmoid

    /// <summary>
    /// Identity (linear) activation function, returning the input unchanged.
    /// </summary>
    let identity: ActivationFunction =
            Activation.identity

    /// <summary>
    /// Hyperbolic tangent activation function, mapping any real input to a
    /// value between -1.0 and 1.0.
    /// </summary>
    let tanh: ActivationFunction =
            Activation.tanh

    /// <summary>
    /// Leaky ReLU activation function, returning x for non-negative inputs and
    /// 0.01 * x for negative inputs.
    /// </summary>
    let leakyReLU: ActivationFunction =
            Activation.leakyReLU

/// <summary>
/// A fully connected feed-forward neural network.
/// </summary>
type NeuralNetwork = Network.Network

/// <summary>
/// Constructors and methods for neural networks.
/// </summary>
/// <remarks>
/// Networks are immutable. Training functions return a new network and do not
/// modify the original network.
/// </remarks>
module NeuralNetwork =

    let private seedInit (maybeSeed: Option<int>,
                          layers: List<int>)
                         : NeuralNetwork =
                         let layerSizes = LazyList.ofList layers
                         let activationF =
                                 fun _ -> Activation.sigmoid
                         let rnd = match maybeSeed with
                                   | Some i -> System.Random(i)
                                   | None -> System.Random()
                         let weightInitF =
                                 fun _ -> rnd.NextDouble()
                                          |> (*) -2.0
                                          |> (+) 1.0
                         Network.init layerSizes activationF weightInitF

    let private throwIfInputNotMatch
                    (network: NeuralNetwork,
                     inputValues: List<float>)
                    : unit =
                    let numOfInputVals = List.length inputValues
                    let firstNeuron = network
                                      |> LazyList.head
                                      |> LazyList.head
                    let inputLayerSize = LazyList.length firstNeuron.weights - 1
                    let errorMsg =
                            "the number of input values (" +
                            sprintf "%i" numOfInputVals +
                            ") does not match the size of the input layer (" +
                            sprintf "%i" inputLayerSize +
                            ")"
                    if numOfInputVals <> inputLayerSize
                    then raise (SizeNotMatch(errorMsg))

    let private throwIfExpectedNotMatch
                    (network: NeuralNetwork,
                     expectedOutput: List<float>)
                    : unit =
                    let numOfExpectedVals = List.length expectedOutput
                    let outputLayerSize = network
                                          |> LazyList.rev
                                          |> LazyList.head
                                          |> LazyList.length
                    let errorMsg =
                            "the number of expected values (" +
                            sprintf "%i" numOfExpectedVals +
                            ") does not match the size of the output layer (" +
                            sprintf "%i" outputLayerSize +
                            ")"
                    if numOfExpectedVals <> outputLayerSize
                    then raise (SizeNotMatch(errorMsg))

    /// <summary>
    /// Creates a randomly initialized neural network.
    /// </summary>
    /// <param name="layers">The size of each layer, from input to output.</param>
    /// <returns>A new neural network.</returns>
    /// <remarks>
    /// All neurons use the sigmoid activation function and weights are
    /// initialized randomly. Use <c>initWithSeed</c> for reproducible results
    /// or <c>customizedInit</c> to choose activation functions and weight
    /// initialization.
    /// </remarks>
    let init (layers: List<int>)
             : NeuralNetwork =
             seedInit (None, layers)

    /// <summary>
    /// Creates a deterministic neural network using a seed.
    /// </summary>
    /// <param name="seed">The pseudorandom number generator seed.</param>
    /// <param name="layers">The size of each layer, from input to output.</param>
    /// <returns>A new deterministic neural network.</returns>
    /// <remarks>
    /// Calling this function with the same seed and layer sizes always returns
    /// the same network. The seed is the first argument in F#.
    /// </remarks>
    let initWithSeed
                (seed: int,
                 layers: List<int>)
                : NeuralNetwork =
                seedInit (Some seed, layers)

    /// <summary>
    /// Creates a neural network with custom activation functions and weights.
    /// </summary>
    /// <param name="layers">The size of each layer, from input to output.</param>
    /// <param name="activationF">
    /// A function receiving the zero-based layer index and returning the
    /// activation function for that layer.
    /// </param>
    /// <param name="weightInitF">
    /// A function receiving the zero-based layer index and returning a weight
    /// for each synapse.
    /// </param>
    /// <returns>A new neural network.</returns>
    let customizedInit
            (layers: List<int>,
             activationF: int -> ActivationFunction,
             weightInitF: int -> float)
            : NeuralNetwork =
            let layerSizes = LazyList.ofList layers
            Network.init layerSizes activationF weightInitF

    /// <summary>
    /// Makes a prediction for the given input values.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <param name="inputValues">
    /// One value per input node, matching the size of the input layer.
    /// </param>
    /// <returns>
    /// One value per output node, matching the size of the output layer.
    /// </returns>
    /// <exception cref="T:Synapses.SizeNotMatch">
    /// Thrown when the input length does not match the input layer size.
    /// </exception>
    let prediction
            (network: NeuralNetwork,
             inputValues: List<float>)
            : List<float> =
            throwIfInputNotMatch(network, inputValues)
            let input = LazyList.ofList inputValues
            Network.output input network false
            |> LazyList.toList

    /// <summary>
    /// Makes a prediction for the given input values in parallel.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <param name="inputValues">
    /// One value per input node, matching the size of the input layer.
    /// </param>
    /// <returns>
    /// One value per output node, matching the size of the output layer.
    /// </returns>
    /// <remarks>
    /// Useful for networks with large layers. For small networks
    /// <c>prediction</c> is usually faster.
    /// </remarks>
    /// <exception cref="T:Synapses.SizeNotMatch">
    /// Thrown when the input length does not match the input layer size.
    /// </exception>
    let parPrediction
            (network: NeuralNetwork,
             inputValues: List<float>)
            : List<float> =
            throwIfInputNotMatch(network, inputValues)
            let input = LazyList.ofList inputValues
            Network.output input network true
            |> LazyList.toList

    /// <summary>
    /// Calculates the backpropagated errors for a single observation without
    /// modifying the network weights.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <param name="learningRate">
    /// Learning rate parameter kept for API compatibility with
    /// <c>fit</c>; the returned error values do not depend on it.
    /// </param>
    /// <param name="inputValues">
    /// One value per input node, matching the size of the input layer.
    /// </param>
    /// <param name="expectedOutput">
    /// One expected value per output node, matching the size of the output
    /// layer.
    /// </param>
    /// <returns>One error value per input node.</returns>
    /// <exception cref="T:Synapses.SizeNotMatch">
    /// Thrown when the input or expected output length does not match the
    /// corresponding layer size.
    /// </exception>
    let errors (network: NeuralNetwork,
                learningRate: float,
                inputValues: List<float>,
                expectedOutput: List<float>)
               : List<float> =
               throwIfInputNotMatch(network, inputValues)
               throwIfExpectedNotMatch(network, expectedOutput)
               let input = LazyList.ofList inputValues
               let expOutput = LazyList.ofList expectedOutput
               let ers = Network.errors
                                learningRate
                                input
                                expOutput
                                network
                                false
               LazyList.toList ers

    /// <summary>
    /// Calculates the backpropagated errors for a single observation in
    /// parallel without modifying the network weights.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <param name="learningRate">
    /// Learning rate parameter kept for API compatibility with
    /// <c>fit</c>; the returned error values do not depend on it.
    /// </param>
    /// <param name="inputValues">
    /// One value per input node, matching the size of the input layer.
    /// </param>
    /// <param name="expectedOutput">
    /// One expected value per output node, matching the size of the output
    /// layer.
    /// </param>
    /// <returns>One error value per input node.</returns>
    /// <remarks>
    /// Useful for networks with large layers. For small networks
    /// <c>errors</c> is usually faster.
    /// </remarks>
    /// <exception cref="T:Synapses.SizeNotMatch">
    /// Thrown when the input or expected output length does not match the
    /// corresponding layer size.
    /// </exception>
    let parErrors (network: NeuralNetwork,
                   learningRate: float,
                   inputValues: List<float>,
                   expectedOutput: List<float>)
                  : List<float> =
                  throwIfInputNotMatch(network, inputValues)
                  throwIfExpectedNotMatch(network, expectedOutput)
                  let input = LazyList.ofList inputValues
                  let expOutput = LazyList.ofList expectedOutput
                  let ers = Network.errors
                                    learningRate
                                    input
                                    expOutput
                                    network
                                    true
                  LazyList.toList ers

    /// <summary>
    /// Returns a new network with weights adjusted to a single observation.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <param name="learningRate">
    /// Controls how strongly the weights are adjusted.
    /// </param>
    /// <param name="inputValues">
    /// One value per input node, matching the size of the input layer.
    /// </param>
    /// <param name="expectedOutput">
    /// One expected value per output node, matching the size of the output
    /// layer.
    /// </param>
    /// <returns>A new, trained neural network.</returns>
    /// <remarks>
    /// The original network is unchanged. To train with multiple observations,
    /// fold over the dataset and fit each observation in sequence.
    /// </remarks>
    /// <exception cref="T:Synapses.SizeNotMatch">
    /// Thrown when the input or expected output length does not match the
    /// corresponding layer size.
    /// </exception>
    let fit (network: NeuralNetwork,
             learningRate: float,
             inputValues: List<float>,
             expectedOutput: List<float>)
            : NeuralNetwork =
            throwIfInputNotMatch(network, inputValues)
            throwIfExpectedNotMatch(network, expectedOutput)
            let input = LazyList.ofList inputValues
            let expOutput = LazyList.ofList expectedOutput
            Network.fitted learningRate input expOutput network false

    /// <summary>
    /// Returns a new network with weights adjusted to a single observation in
    /// parallel.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <param name="learningRate">
    /// Controls how strongly the weights are adjusted.
    /// </param>
    /// <param name="inputValues">
    /// One value per input node, matching the size of the input layer.
    /// </param>
    /// <param name="expectedOutput">
    /// One expected value per output node, matching the size of the output
    /// layer.
    /// </param>
    /// <returns>A new, trained neural network.</returns>
    /// <remarks>
    /// Useful for networks with large layers. For small networks <c>fit</c>
    /// is usually faster.
    /// </remarks>
    /// <exception cref="T:Synapses.SizeNotMatch">
    /// Thrown when the input or expected output length does not match the
    /// corresponding layer size.
    /// </exception>
    let parFit (network: NeuralNetwork,
                learningRate: float,
                inputValues: List<float>,
                expectedOutput: List<float>)
               : NeuralNetwork =
               throwIfInputNotMatch(network, inputValues)
               throwIfExpectedNotMatch(network, expectedOutput)
               let input = LazyList.ofList inputValues
               let expOutput = LazyList.ofList expectedOutput
               Network.fitted learningRate input expOutput network true

    /// <summary>
    /// Returns the JSON representation of the network.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <returns>The JSON representation of the network.</returns>
    /// <remarks>
    /// The JSON format is compatible with the other Synapses
    /// implementations and can be restored with <c>ofJson</c>.
    /// </remarks>
    let toJson (network: NeuralNetwork): string =
            Network.toJson network

    /// <summary>
    /// Parses a neural network from its JSON representation.
    /// </summary>
    /// <param name="json">
    /// A JSON string produced by <c>toJson</c> or a compatible Synapses
    /// implementation.
    /// </param>
    /// <returns>The parsed neural network.</returns>
    let ofJson (json: string): NeuralNetwork =
            Network.fromJson json

    /// <summary>
    /// Returns an SVG drawing of the neural network.
    /// </summary>
    /// <param name="network">The neural network.</param>
    /// <returns>The SVG drawing as a string.</returns>
    /// <remarks>
    /// The color of each neuron depends on its activation function and the
    /// opacity of each synapse depends on its weight.
    /// </remarks>
    let toSvg (network: NeuralNetwork): string =
            Draw.networkSVG network

/// <summary>
/// A fitted data preprocessor that encodes and decodes datapoints.
/// </summary>
type DataPreprocessor = Preprocessor.Preprocessor

/// <summary>
/// Creates and uses data preprocessors.
/// </summary>
/// <remarks>
/// A preprocessor one-hot encodes discrete attributes and min-max normalizes
/// continuous attributes. Attribute order in encoded datapoints follows the
/// order passed to <c>init</c>.
/// </remarks>
module DataPreprocessor =

    /// <summary>
    /// Creates a preprocessor by scanning a dataset.
    /// </summary>
    /// <param name="keysWithDiscreteFlags">
    /// A list of attribute names paired with true for discrete attributes and
    /// false for continuous attributes.
    /// </param>
    /// <param name="datapoints">
    /// A sequence of string-valued datapoint maps containing every attribute.
    /// </param>
    /// <returns>A fitted data preprocessor.</returns>
    /// <remarks>
    /// The dataset sequence is consumed once to discover discrete values and
    /// continuous minimum and maximum values.
    /// </remarks>
    let init (keysWithDiscreteFlags: List<string * bool>,
              datapoints: seq<Map<string, string>>)
             : DataPreprocessor =
             let keysWithFlags =
                        LazyList.ofList keysWithDiscreteFlags
             let dataset = LazyList.ofSeq datapoints
             Preprocessor.init keysWithFlags dataset

    /// <summary>
    /// Encodes a datapoint into a list of floats between 0.0 and 1.0.
    /// </summary>
    /// <param name="dataPreprocessor">The fitted data preprocessor.</param>
    /// <param name="datapoint">A string-valued datapoint map.</param>
    /// <returns>The encoded values in attribute order.</returns>
    let encodedDatapoint
             (dataPreprocessor: DataPreprocessor,
              datapoint: Map<string, string>)
             : List<float> =
             Preprocessor.encode dataPreprocessor datapoint
             |> LazyList.toList

    /// <summary>
    /// Decodes encoded values back into a string-valued datapoint map.
    /// </summary>
    /// <param name="dataPreprocessor">The fitted data preprocessor.</param>
    /// <param name="encodedValues">The encoded values of a datapoint.</param>
    /// <returns>A map of attribute names to decoded string values.</returns>
    let decodedDatapoint
             (dataPreprocessor: DataPreprocessor,
              encodedValues: List<float>)
             : Map<string, string> =
             encodedValues
             |> LazyList.ofList
             |> Preprocessor.decode dataPreprocessor

    /// <summary>
    /// Returns the JSON representation of the preprocessor.
    /// </summary>
    /// <param name="dataPreprocessor">The fitted data preprocessor.</param>
    /// <returns>The JSON representation of the preprocessor.</returns>
    /// <remarks>
    /// The JSON format is compatible with the other Synapses
    /// implementations and can be restored with <c>ofJson</c>.
    /// </remarks>
    let toJson (dataPreprocessor: DataPreprocessor)
               : string =
               Preprocessor.toJson dataPreprocessor

    /// <summary>
    /// Parses a preprocessor from its JSON representation.
    /// </summary>
    /// <param name="json">
    /// A JSON string produced by <c>toJson</c> or a compatible Synapses
    /// implementation.
    /// </param>
    /// <returns>The parsed data preprocessor.</returns>
    let ofJson (json: string)
                 : DataPreprocessor =
                 Preprocessor.fromJson json

/// <summary>
/// Evaluation metrics for neural networks.
/// </summary>
module Statistics =

    /// <summary>
    /// Returns the root-mean-square error (RMSE) for expected and predicted
    /// values.
    /// </summary>
    /// <param name="expectedWithOutputValues">
    /// A sequence of pairs containing expected and predicted value lists.
    /// </param>
    /// <returns>The root-mean-square error.</returns>
    let rootMeanSquareError
                (expectedWithOutputValues: seq<List<float> * List<float>>)
                : float =
                expectedWithOutputValues
                |> LazyList.ofSeq
                |> LazyList.map (fun (yHat, y) -> (LazyList.ofSeq yHat, LazyList.ofSeq y))
                |> Mathematics.rootMeanSquareError
