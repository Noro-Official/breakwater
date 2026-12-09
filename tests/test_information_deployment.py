from breakwater_qec.information import WITNESS_REQUIRES, DecoderSpec, Deployment, InformationSet, decoder


def test_obtainable_and_deployment_are_separate():
    assert decoder("F").deployment is Deployment.SIMULATION_ONLY and not decoder("F").deployable
    e = decoder("E")
    assert e.deployable and e.deployment is Deployment.END_OF_SHOT and e.requirements
    w = DecoderSpec("W", InformationSet.WITNESS, False, timing=Deployment.STREAMING)
    assert w.deployable and w.deployment is Deployment.STREAMING
    assert all(r in w.requirements for r in WITNESS_REQUIRES)  # latency and a sensor are required
    assert decoder("D0").deployment is Deployment.END_OF_SHOT
