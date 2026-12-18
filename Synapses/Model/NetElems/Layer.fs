/// <exclude/>
module Synapses.Model.Layer

open FSharpx.Collections
open Synapses.Model
open Synapses.Model.NetElems

type Layer = LazyList<Neuron.Neuron>

type SerializableLayer =
        List<Neuron.SerializableNeuron>

let init (inputSize: int)
         (outputSize: int)
         (activationF: Activation.Function)
         (weightInitF: unit -> unit -> float)
         : Layer =
    id
    |> Seq.initInfinite
    |> LazyList.ofSeq
    |> LazyList.take outputSize
    |> LazyList.map
        (fun _ ->
            Neuron.init
                inputSize
                activationF
                (weightInitF())
        )

let output (input: LazyList<float>)
           (layer: Layer)
           (inParallel: bool)
           : LazyList<float> =
    if inParallel then
        let inputList = LazyList.toList input
        layer
        |> LazyList.toList
        |> Array.ofList
        |> Array.Parallel.map (fun neuron ->
            Neuron.output (LazyList.ofList inputList) neuron)
        |> Array.toList
        |> LazyList.ofList
    else
        LazyList.map
            (Neuron.output input)
            layer

let backPropagated
        (learnRate: float)
        (input: LazyList<float>)
        (outWithErrors: LazyList<float * float>)
        (layer: Layer)
        (inParallel: bool)
        : LazyList<float> * Layer =
    let (errorsMulti, newLayer) =
        if inParallel then
            let inputList = LazyList.toList input

            let results =
                List.zip (LazyList.toList layer) (LazyList.toList outWithErrors)
                |> Array.ofList
                |> Array.Parallel.map (fun (neuron, outWithError) ->
                    let inDiffs, newNeuron =
                        Neuron.backPropagated
                            learnRate
                            (LazyList.ofList inputList)
                            outWithError
                            neuron

                    let realizedInDiffs =
                        inDiffs
                        |> LazyList.toList
                        |> LazyList.ofList

                    let realizedNeuron =
                        { newNeuron with
                            weights =
                                newNeuron.weights
                                |> LazyList.toList
                                |> LazyList.ofList }

                    realizedInDiffs, realizedNeuron)

            let errorsMulti =
                results
                |> Array.map fst
                |> Array.toList
                |> LazyList.ofList

            let newLayer =
                results
                |> Array.map snd
                |> Array.toList
                |> LazyList.ofList

            (errorsMulti, newLayer)
        else
            LazyList.map2
                (Neuron.backPropagated learnRate input)
                outWithErrors
                layer
            |> Utilities.lazyUnzip

    let errors = LazyList.fold
                    (LazyList.map2 (+))
                    (LazyList.repeat 0.0)
                    errorsMulti
    (errors, newLayer)

let serialized
        (layer: Layer):
        SerializableLayer =
    layer
    |> LazyList.toList
    |> List.map Neuron.serialized

let deserialized
    (s: SerializableLayer)
    : Layer =
    s
    |> List.map Neuron.deserialized
    |> LazyList.ofList
