/** Deterministic Mulberry32 pseudo-random number generator. */
export function createRandom(seed = 42) {
  let state = seed >>> 0;

  const random = () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };

  random.int = (min, maxInclusive) => {
    if (!Number.isInteger(min) || !Number.isInteger(maxInclusive) || maxInclusive < min) {
      throw new TypeError('random.int requires integer bounds with max >= min.');
    }
    return Math.floor(random() * (maxInclusive - min + 1)) + min;
  };

  random.choice = (values) => {
    if (!Array.isArray(values) || values.length === 0) {
      throw new TypeError('random.choice requires a non-empty array.');
    }
    return values[random.int(0, values.length - 1)];
  };

  random.shuffle = (values) => {
    const copy = [...values];
    for (let index = copy.length - 1; index > 0; index -= 1) {
      const swapIndex = random.int(0, index);
      [copy[index], copy[swapIndex]] = [copy[swapIndex], copy[index]];
    }
    return copy;
  };

  random.normal = (mean = 0, standardDeviation = 1) => {
    let u = 0;
    let v = 0;
    while (u === 0) u = random();
    while (v === 0) v = random();
    const standardNormal = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    return mean + standardDeviation * standardNormal;
  };

  return random;
}
