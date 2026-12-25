// Unit tests may only connect to loopback listeners created in this test process.
import net from 'node:net';
import dns from 'node:dns';
import { syncBuiltinESMExports } from 'node:module';

process.env.DOTENV_CONFIG_PATH = '/dev/null';
const listeners = new Set();
const listen = net.Server.prototype.listen;
net.Server.prototype.listen = function (...args) {
  this.once('listening', () => listeners.add(this));
  this.once('close', () => listeners.delete(this));
  return listen.apply(this, args);
};

function deny() {
  process.exitCode = 1;
  throw new Error('UNIT_EXTERNAL_NETWORK_BLOCKED');
}

const connect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function (...args) {
  const [options, host] = Array.isArray(args[0]) ? args[0] : args;
  const target = typeof options === 'object' ? options : { port: options, host };
  if (!['127.0.0.1', '::1'].includes(target.host) || target.path) return deny();
  for (const server of listeners) {
    const address = server.address();
    if (address && target.host === address.address && Number(target.port) === address.port) {
      return connect.apply(this, args);
    }
  }
  // Connection-failure tests deliberately target closed loopback ports.
  throw new Error('UNIT_LOOPBACK_NOT_LISTENING');
};

const lookup = dns.lookup;
const lookupAsync = dns.promises.lookup;
for (const api of [dns, dns.promises, dns.Resolver.prototype, dns.promises.Resolver.prototype]) {
  for (const key of Object.getOwnPropertyNames(api)) {
    if (/^(lookup|resolve|reverse)/.test(key)) api[key] = deny;
  }
}
function literal(host) {
  if (host === 'localhost') return '127.0.0.1';
  if (net.isIP(host)) return host;
  return deny();
}
dns.lookup = (host, ...args) => lookup(literal(host), ...args);
dns.promises.lookup = async (host, ...args) => lookupAsync(literal(host), ...args);
syncBuiltinESMExports();
