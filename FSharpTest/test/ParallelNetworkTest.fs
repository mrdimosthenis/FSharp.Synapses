module ParallelNetworkTest

open Xunit
open Synapses

type ``parallel network tests``() =

    let network = NeuralNetwork.initWithSeed(1000, [ 4; 6; 5; 3 ])
    let inputValues = [ 1.0; 0.5625; 0.511111; 0.47619 ]
    let expectedOutput = [ 0.2; 0.8; 0.01 ]
    let learningRate = 0.1

    [<Fact>]
    let ``parallel prediction matches serial prediction``() =
        let serialResult = NeuralNetwork.prediction(network, inputValues)
        let parallelResult = NeuralNetwork.parPrediction(network, inputValues)
        TestHelpers.assertClose serialResult parallelResult

    [<Fact>]
    let ``parallel errors match serial errors``() =
        let serialResult =
            NeuralNetwork.errors(network, learningRate, inputValues, expectedOutput)
        let parallelResult =
            NeuralNetwork.parErrors(network, learningRate, inputValues, expectedOutput)
        TestHelpers.assertClose serialResult parallelResult

    [<Fact>]
    let ``parallel fit matches serial fit``() =
        let serialResult =
            NeuralNetwork.fit(network, learningRate, inputValues, expectedOutput)
            |> fun fitted -> NeuralNetwork.prediction(fitted, inputValues)
        let parallelResult =
            NeuralNetwork.parFit(network, learningRate, inputValues, expectedOutput)
            |> fun fitted -> NeuralNetwork.prediction(fitted, inputValues)
        TestHelpers.assertClose serialResult parallelResult
