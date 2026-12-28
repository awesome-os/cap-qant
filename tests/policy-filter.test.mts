import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_SAFE_ENVELOPE,
  assertPolicyAdmission,
  createQantRingClient,
  evaluatePolicyAdmission,
  toPolicyEnvelope,
  type PolicyConfig,
} from '../src-ts/index.mts';

const QANT_POLICY: PolicyConfig = {
  allowedCaps: ['npu', 'arena', 'clock'],
  denyList: ['hw.flash'],
  requireDeterministicSeed: true,
  envelope: toPolicyEnvelope(DEFAULT_SAFE_ENVELOPE),
};

test('policy filter admits nominal Q.ANT sensor metrics within DEFAULT_SAFE_ENVELOPE', () => {
  const sensors = createQantRingClient({ backend: 'cpu-sim', capabilities: ['npu'] }).info().sensors;
  const decision = evaluatePolicyAdmission(
    {
      requiredCaps: ['npu'],
      grantedCaps: ['npu', 'arena'],
      seed: 1337,
      metrics: { ...sensors },
    },
    QANT_POLICY,
  );
  assert.equal(decision.allowed, true);
  assert.equal(decision.ruleId, 'allow');
  assert.doesNotThrow(() =>
    assertPolicyAdmission(
      {
        requiredCaps: ['npu'],
        grantedCaps: ['npu', 'arena'],
        seed: 1337,
        metrics: { ...sensors },
      },
      QANT_POLICY,
    ),
  );
});

test('policy filter denies out-of-envelope Q.ANT hardware metrics and core rule violations', () => {
  const sensors = createQantRingClient({ backend: 'cpu-sim', capabilities: ['npu'] }).info().sensors;

  const overTemp = evaluatePolicyAdmission(
    {
      requiredCaps: ['npu'],
      grantedCaps: ['npu'],
      seed: 1337,
      metrics: { ...sensors, tempPd1: DEFAULT_SAFE_ENVELOPE.maxTempC + 10 },
    },
    QANT_POLICY,
  );
  assert.equal(overTemp.allowed, false);
  assert.equal(overTemp.ruleId, 'envelope-exceeded');

  const railOutOfRange = evaluatePolicyAdmission(
    {
      requiredCaps: ['npu'],
      grantedCaps: ['npu'],
      seed: 1337,
      metrics: { ...sensors, voltage12v: 14.0 },
    },
    QANT_POLICY,
  );
  assert.equal(railOutOfRange.allowed, false);
  assert.equal(railOutOfRange.ruleId, 'envelope-exceeded');

  assert.throws(
    () =>
      assertPolicyAdmission(
        {
          requiredCaps: ['npu'],
          grantedCaps: ['npu'],
          seed: 1337,
          metrics: { ...sensors, current12v: DEFAULT_SAFE_ENVELOPE.maxCurrent12vA + 1 },
        },
        QANT_POLICY,
      ),
    /envelope-exceeded/,
  );

  assert.equal(
    evaluatePolicyAdmission({ requiredCaps: ['hw.flash'], grantedCaps: ['hw.flash'], seed: 1 }, QANT_POLICY)
      .ruleId,
    'policy-denied',
  );
  assert.equal(
    evaluatePolicyAdmission({ requiredCaps: ['npu'], grantedCaps: ['clock'], seed: 1 }, QANT_POLICY).ruleId,
    'cap-missing',
  );
  assert.equal(
    evaluatePolicyAdmission({ requiredCaps: ['npu'], grantedCaps: ['npu'] }, QANT_POLICY).ruleId,
    'seed-required',
  );
  assert.equal(
    evaluatePolicyAdmission(
      { requiredCaps: ['npu'], grantedCaps: ['npu'], seed: 1, revoked: true },
      QANT_POLICY,
    ).ruleId,
    'trust-revoked',
  );
});
