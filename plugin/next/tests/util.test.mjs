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

test('only real Stash media routes are rewritten, not other sites that share a path prefix', () => {
  const cdn = 'https://cdn.example.net/performer/44/d6/2b/39ee8f/poster/name.jpeg';
  assert.equal(isStashAsset(cdn), false);
  assert.equal(displayImage(cdn), cdn);
  assert.equal(isStashAsset('http://lan.example:9999/performer/3348/image?t=1'), true);
  assert.equal(isStashAsset('/scene/29789/screenshot'), true);
  assert.equal(isStashAsset('/scene/29789/stream.mp4'), true);
  assert.equal(isStashAsset('/image/5/thumbnail'), true);
  assert.equal(isStashAsset('https://www.iafd.com/graphics/headshots/x.jpg'), false);
});
