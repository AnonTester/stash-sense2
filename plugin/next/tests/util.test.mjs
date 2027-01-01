import test from 'node:test';
import assert from 'node:assert/strict';
import { displayImage, isStashAsset } from '../util.js';

test('Stash media with a LAN address becomes relative', () => {
  assert.equal(displayImage('http://stash.example:9999/performer/12/image?t=5'), '/performer/12/image?t=5');
  assert.equal(displayImage('http://other.example:9999/scene/3/screenshot'), '/scene/3/screenshot');
});
test('stash-box images stay external', () => {
  assert.equal(isStashAsset('https://cdn.example.org/images/ab/cd/x.jpg'), false);
  assert.match(displayImage('https://stashdb.org/images/ab/cd/x.jpg'), /^https:\/\/stashdb\.org\/images\/.*size=600/);
  assert.equal(displayImage(null), null);
});
