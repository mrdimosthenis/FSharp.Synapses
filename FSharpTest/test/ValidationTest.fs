module ValidationTest

open Xunit
open Synapses

type ``validation tests``() =

    let network = NeuralNetwork.initWithSeed(1000, [ 2; 3; 1 ])

    [<Fact>]
    let ``prediction rejects mismatched input size``() =
        Assert.Throws<SizeNotMatch>(fun () ->
            NeuralNetwork.prediction(network, [ 0.2 ])
            |> ignore)

    [<Fact>]
    let ``errors rejects mismatched input size``() =
        Assert.Throws<SizeNotMatch>(fun () ->
            NeuralNetwork.errors(network, 0.1, [ 0.2 ], [ 0.9 ])
            |> ignore)

    [<Fact>]
    let ``errors rejects mismatched expected output size``() =
        Assert.Throws<SizeNotMatch>(fun () ->
            NeuralNetwork.errors(network, 0.1, [ 0.2; 0.6 ], [ 0.9; 0.1 ])
            |> ignore)

    [<Fact>]
    let ``fit rejects mismatched input size``() =
        Assert.Throws<SizeNotMatch>(fun () ->
            NeuralNetwork.fit(network, 0.1, [ 0.2 ], [ 0.9 ])
            |> ignore)

    [<Fact>]
    let ``fit rejects mismatched expected output size``() =
        Assert.Throws<SizeNotMatch>(fun () ->
            NeuralNetwork.fit(network, 0.1, [ 0.2; 0.6 ], [ 0.9; 0.1 ])
            |> ignore)
