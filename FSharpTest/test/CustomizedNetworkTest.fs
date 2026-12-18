module CustomizedNetworkTest

open Xunit
open FsUnit.Xunit
open Synapses

type ``customized network tests``() =

    let layers = [ 4; 6; 8; 5; 3 ]

    let activationF layerIndex =
        match layerIndex with
        | 0 -> ActivationFunction.sigmoid
        | 1 -> ActivationFunction.identity
        | 2 -> ActivationFunction.leakyReLU
        | _ -> ActivationFunction.tanh

    let rnd = System.Random(1000)

    let weightInitF _layerIndex =
        1.0 - 2.0 * rnd.NextDouble()

    let justCreatedNeuralNetwork =
        NeuralNetwork.customizedInit (layers, activationF, weightInitF)

    let justCreatedNeuralNetworkJson =
        NeuralNetwork.toJson (justCreatedNeuralNetwork)

    [<Fact>]
    let ``just created neural network of/to json``() =
       NeuralNetwork.ofJson justCreatedNeuralNetworkJson
        |> NeuralNetwork.toJson
        |> should equal justCreatedNeuralNetworkJson

    let neuralNetwork =
        System.IO.Path.Combine(System.AppContext.BaseDirectory, "resources", "network.json")
        |> System.IO.File.ReadAllText
        |> NeuralNetwork.ofJson
    
    let neuralNetworkSvg =
        System.IO.Path.Combine(System.AppContext.BaseDirectory, "resources", "drawing.svg")
        |> System.IO.File.ReadAllText

    let inputValues = [ 1.0; 0.5625; 0.511111; 0.47619 ]

    let expectedOutput = [ 0.4; 0.05; 0.2 ]

    let prediction =
        NeuralNetwork.prediction (neuralNetwork, inputValues)

    [<Fact>]
    let ``neural network prediction``() =
        TestHelpers.assertClose
            [ -0.013959435951885571
              -0.16770539176070537
              0.6127887629040738 ]
            prediction

    let learningRate = 0.01

    [<Fact>]
    let ``neural network normal errors``() =
        let errors =
            NeuralNetwork.errors (
                                    neuralNetwork,
                                    learningRate,
                                    inputValues,
                                    expectedOutput
                                )
        TestHelpers.assertClose
            [ 0.14495700304044301
              0.11960218732357267
              -0.020697751199962006
              0.16262549411136246 ]
            errors

    [<Fact>]
    let ``neural network zero errors``() =
        let errors =
            NeuralNetwork.errors (
                                    neuralNetwork,
                                    learningRate,
                                    inputValues,
                                    prediction
                                )
        TestHelpers.assertClose [ 0.0; 0.0; 0.0; 0.0 ] errors

    let fitNeuralNetwork =
        NeuralNetwork.fit (
                          neuralNetwork,
                          learningRate,
                          inputValues,
                          expectedOutput
                          )

    [<Fact>]
    let ``fit neural network prediction``() =
        let prediction =
            NeuralNetwork.prediction(fitNeuralNetwork, inputValues)
        TestHelpers.assertClose
            [ 0.042739578764603055; -0.15125974009365789; 0.56323632123593514 ]
            prediction
    
    [<Fact>]
    let ``neural network to svg``() =
        NeuralNetwork.toSvg neuralNetwork
        |> should equal neuralNetworkSvg
