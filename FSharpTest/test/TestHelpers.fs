module TestHelpers

open Xunit

let private tolerance (expected: float) =
    System.Math.Max(1.0e-9, abs expected * 1.0e-9)

let assertClose (expected: float list) (actual: float list) =
    Assert.Equal(List.length expected, List.length actual)

    List.iter2
        (fun expectedValue actualValue ->
            let delta = tolerance expectedValue
            Assert.InRange(actualValue, expectedValue - delta, expectedValue + delta))
        expected
        actual

let assertFloatClose (expected: float) (actual: float) =
    let delta = tolerance expected
    Assert.InRange(actual, expected - delta, expected + delta)
