import './unit-network.mjs';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BackendTools } from '../src/agent/tools/backend-tools.js';
import { CustomToolsController } from '../src/agent/custom-tools.controller.js';
import { INSTALLATION_OWNER_ONLY } from '../src/auth/installation-owner.decorator.js';
import { ApiAuthGuard } from '../src/auth/api-auth.guard.js';
import type { PrismaService } from '../src/prisma/prisma.service.js';

const ownerRoute = (name: string) =>
  Reflect.getMetadata(INSTALLATION_OWNER_ONLY, (CustomToolsController.prototype as any)[name]);
const profile = (id: string, tenantId: string, baseUrl = 'https://8.8.8.8/v1') => ({
  id,
  tenantId,
  displayName: `Profile ${id}`,
  baseUrl,
  allowLocalHttp: false,
  privateNetworkAccess: false,
  privateDestinationAddresses: [],
  authStrategy: 'NONE',
  tokenUrl: null,
  clientId: null,
  enabled: true,
  createdAt: new Date(0),
  updatedAt: new Date(0),
});

function approvalFixture() {
  const row: any = {
    ...profile('atomic', 'tenant-a', 'https://atomic.example.test/'),
    privateNetworkAccess: true,
    authStrategy: 'ATOMIC_COOKIE_REFRESH',
  };
  const approvals: any[] = [];
  const audit: any[] = [];
  const matchesStatus = (approval: any, status: any) =>
    typeof status === 'string' ? approval.status === status : !status || status.in?.includes(approval.status);
  const db: any = {
    customToolConnectionProfile: {
      findUnique: async ({ where }: any) => where.tenantId_id.tenantId === row.tenantId && where.tenantId_id.id === row.id ? row : null,
      update: async ({ data }: any) => Object.assign(row, data),
      findMany: async () => [row],
    },
    privateDestinationApproval: {
      findFirst: async ({ where }: any) => approvals.filter((item) =>
        (where.id === undefined || item.id === where.id) &&
        (where.tenantId === undefined || item.tenantId === where.tenantId) &&
        (where.profileId === undefined || item.profileId === where.profileId) && matchesStatus(item, where.status),
      ).sort((a, b) => b.createdAt.getTime() - a.createdAt.getTime())[0] ?? null,
      create: async ({ data }: any) => {
        const item = { id: `approval-${approvals.length + 1}`, createdAt: new Date(), updatedAt: new Date(), ...data };
        approvals.push(item);
        return item;
      },
      update: async ({ where, data }: any) => Object.assign(approvals.find((item) => item.id === where.id), data),
      updateMany: async ({ where, data }: any) => {
        let count = 0;
        for (const item of approvals) if ((where.id === undefined || item.id === where.id) && (where.tenantId === undefined || item.tenantId === where.tenantId) && (where.profileId === undefined || item.profileId === where.profileId) && matchesStatus(item, where.status)) { Object.assign(item, data); count++; }
        return { count };
      },
    },
    auditLog: { create: async ({ data }: any) => { audit.push(data); return data; } },
  };
  db.$transaction = async (run: any) => run(db);
  const tools = new BackendTools(db as PrismaService);
  tools['profiles'].resolvePrivateDestination = async (endpoint: string) => {
    const url = new URL(endpoint);
    return { hostname: url.hostname, port: Number(url.port || 443), addresses: [url.hostname.startsWith('new') ? '172.22.3.204' : '172.22.3.203'] };
  };
  return { tools, row, approvals, audit };
}

test('connection profile CRUD scopes reads and writes to the authenticated tenant and returns metadata only', async () => {
  const rows = new Map<string, any>();
  const db = {
    customToolConnectionProfile: {
      create: async ({ data }: any) => {
        rows.set(`${data.tenantId}:${data.id}`, {
          enabled: true,
          ...data,
          createdAt: new Date(0),
          updatedAt: new Date(0),
        });
        return rows.get(`${data.tenantId}:${data.id}`);
      },
      findUnique: async ({ where }: any) =>
        rows.get(`${where.tenantId_id.tenantId}:${where.tenantId_id.id}`) ?? null,
      findMany: async ({ where }: any) => [...rows.values()].filter((row) => row.tenantId === where.tenantId),
      update: async ({ where, data }: any) => {
        const row = rows.get(`${where.tenantId_id.tenantId}:${where.tenantId_id.id}`);
        Object.assign(row, data);
        return row;
      },
      delete: async ({ where }: any) => rows.delete(`${where.tenantId_id.tenantId}:${where.tenantId_id.id}`),
    },
    privateDestinationApproval: { findFirst: async () => null, updateMany: async () => ({ count: 0 }) },
    auditLog: { create: async () => ({}) },
    customTool: { count: async () => 0 },
    customToolConnectionCredential: { count: async () => 0 },
    $transaction: async (run: any) => run(db),
  };
  const tools = new BackendTools(db as unknown as PrismaService);
  const created = await tools.createConnectionProfile(
    { id: 'crm', displayName: 'CRM', baseUrl: 'https://8.8.8.8/v1' },
    'tenant-a',
  );
  assert.deepEqual(created, {
    id: 'crm',
    displayName: 'CRM',
    baseUrl: 'https://8.8.8.8/v1',
    allowLocalHttp: false,
    privateNetworkAccess: false,
    privateDestinationAddresses: [],
    tokenUrl: null,
    clientId: null,
    authStrategy: 'NONE',
    enabled: true,
    authenticationCapabilities: { atomicPerUserLogin: false, oauth2Refresh: false },
    host: '8.8.8.8',
    trustedInternal: false,
    destinationApproval: null,
    createdAt: new Date(0),
    updatedAt: new Date(0),
  });
  assert.doesNotMatch(JSON.stringify(created), /ciphertext|secret|accessToken|refreshToken/i);
  await assert.rejects(tools.getConnectionProfile('crm', 'tenant-b'), /CONNECTION_PROFILE_NOT_FOUND/);
  const updated = await tools.updateConnectionProfile(
    'crm',
    { displayName: 'CRM v2', enabled: false },
    'tenant-a',
    'owner-user',
  );
  assert.equal(updated.displayName, 'CRM v2');
  assert.equal(updated.enabled, false);
  assert.deepEqual(await tools.deleteConnectionProfile('crm', 'tenant-a'), { id: 'crm', deleted: true });
});

test('connection profile CRUD routes retain bearer authentication and installation-owner authorization', () => {
  assert.ok((Reflect.getMetadata('__guards__', CustomToolsController) ?? []).includes(ApiAuthGuard));
  for (const name of [
    'createConnection',
    'updateConnection',
    'deleteConnection',
  ])
    assert.equal(ownerRoute(name), true);
  for (const name of ['connections', 'getConnection', 'requestPrivateDestinationApproval', 'approvePrivateDestination', 'rejectPrivateDestination', 'revokePrivateDestination'])
    assert.equal(Reflect.getMetadata(INSTALLATION_OWNER_ONLY, (CustomToolsController.prototype as any)[name]), undefined);
  assert.equal(ownerRoute('availableConnections'), undefined);
  for (const name of ['connectUser', 'disconnectUser', 'userConnectionStatus'])
    assert.equal(ownerRoute(name), undefined);
});

test('profile capabilities come from enabled database configuration and ordinary users get metadata only', async () => {
  const rows = [
    { ...profile('atomic', 'tenant-a', 'https://8.8.8.8/'), authStrategy: 'ATOMIC_COOKIE_REFRESH' },
    { ...profile('atomic-disabled', 'tenant-a', 'https://8.8.8.8/'), authStrategy: 'ATOMIC_COOKIE_REFRESH', enabled: false },
    { ...profile('not-allowlisted', 'tenant-a', 'https://8.8.8.8/'), authStrategy: 'ATOMIC_COOKIE_REFRESH' },
    { ...profile('wrong-origin', 'tenant-a', 'https://1.1.1.1/'), authStrategy: 'ATOMIC_COOKIE_REFRESH' },
    {
      ...profile('oauth', 'tenant-a', 'https://8.8.8.8/'),
      authStrategy: 'OAUTH2_REFRESH',
      tokenUrl: 'https://8.8.8.8/token',
      clientId: 'public-client',
    },
  ];
  const db = {
    customToolConnectionProfile: {
      findMany: async ({ where }: any) => rows.filter((row) => row.tenantId === where.tenantId),
      findUnique: async ({ where }: any) => rows.find((row) => row.tenantId === where.tenantId_id.tenantId && row.id === where.tenantId_id.id) ?? null,
    },
  };
  const tools = new BackendTools(db as unknown as PrismaService);
  const listed = await tools.listConnectionProfiles('tenant-a');
  const byId = Object.fromEntries(listed.map((row: any) => [row.id, row]));
  assert.deepEqual(byId.atomic.authenticationCapabilities, { atomicPerUserLogin: true, oauth2Refresh: false });
  assert.deepEqual(byId['atomic-disabled'].authenticationCapabilities, { atomicPerUserLogin: false, oauth2Refresh: false });
  assert.deepEqual(byId['not-allowlisted'].authenticationCapabilities, { atomicPerUserLogin: true, oauth2Refresh: false });
  assert.deepEqual(byId['wrong-origin'].authenticationCapabilities, { atomicPerUserLogin: true, oauth2Refresh: false });
  assert.deepEqual(byId.oauth.authenticationCapabilities, { atomicPerUserLogin: false, oauth2Refresh: true });
  const detail = await tools.getConnectionProfile('atomic', 'tenant-a');
  assert.deepEqual(detail.authenticationCapabilities, byId.atomic.authenticationCapabilities);
  assert.doesNotMatch(JSON.stringify(listed), /ciphertext|secret|accessToken|refreshToken/i);
  const available = await tools.listAvailableUserConnections('tenant-a');
  assert.deepEqual(available.map((item: any) => item.id), ['atomic', 'not-allowlisted', 'wrong-origin', 'oauth']);
  assert.doesNotMatch(JSON.stringify(available), /baseUrl|tokenUrl|clientId|allowLocalHttp|ciphertext|secret/i);
  assert.deepEqual(await tools.listAvailableUserConnections('tenant-b'), []);
});

test('local Atomic profile approval is stored in PostgreSQL and ignored in production', async () => {
  const previous = process.env.NODE_ENV;
  process.env.NODE_ENV = 'development';
  const rows = new Map<string, any>();
  const db = {
    customToolConnectionProfile: {
      create: async ({ data }: any) => {
        const row = { ...data, enabled: true, createdAt: new Date(0), updatedAt: new Date(0) };
        rows.set(row.id, row);
        return row;
      },
      findUnique: async ({ where }: any) => where.tenantId_id.tenantId === 'tenant-a'
        ? rows.get(where.tenantId_id.id) ?? null
        : null,
      findMany: async () => [...rows.values()],
    },
  };
  try {
    const tools = new BackendTools(db as unknown as PrismaService);
    const created = await tools.createConnectionProfile({
      id: 'atomic-local',
      displayName: 'Atomic local',
      baseUrl: 'http://localhost:3000',
      allowLocalHttp: true,
      authStrategy: 'ATOMIC_COOKIE_REFRESH',
    }, 'tenant-a');
    assert.equal(created.authenticationCapabilities.atomicPerUserLogin, true);
    assert.equal(created.allowLocalHttp, true);
    assert.equal((await tools['profiles'].resolveConnectionProfile('atomic-local', 'tenant-a'))?.loopbackOnly, true);
    process.env.NODE_ENV = 'production';
    await assert.rejects(
      tools.createConnectionProfile({
        id: 'atomic-prod', displayName: 'Atomic prod', baseUrl: 'http://localhost:3000', authStrategy: 'ATOMIC_COOKIE_REFRESH',
      }, 'tenant-a'),
      /INVALID_ENDPOINT/,
    );
    assert.equal((await tools.listConnectionProfiles('tenant-a'))[0].authenticationCapabilities.atomicPerUserLogin, false);
  } finally {
    if (previous === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = previous;
  }
});

test('two custom tools can resolve the same tenant-owned database profile', async () => {
  const rows = ['first_tool', 'second_tool'].map((name, index) => ({
    id: `00000000-0000-4000-8000-${String(index + 1).padStart(12, '0')}`,
    name,
    displayName: name,
    description: 'Use CRM',
    connectionProfile: 'crm',
    endpointUrl: null,
    inputSchema: { type: 'object', properties: {}, required: [], additionalProperties: false },
    configurationVersion: 1,
    enabled: true,
    archivedAt: null,
  }));
  const tools = new BackendTools({
    customToolConnectionProfile: {
      findMany: async ({ where }: any) => (where.tenantId === 'tenant-a' ? [profile('crm', 'tenant-a')] : []),
    },
    customTool: { findMany: async () => rows },
  } as unknown as PrismaService);
  assert.deepEqual(
    (await tools.catalog({ userId: 'user-a', tenantId: 'tenant-a', authMethod: 'jwt' })).map(
      (tool) => tool.name,
    ),
    ['first_tool', 'second_tool'],
  );
  assert.deepEqual(await tools.catalog({ userId: 'user-b', tenantId: 'tenant-b', authMethod: 'jwt' }), []);
});

test('profile references resolve only from the database and reject private URLs', async () => {
  const savedProfile = profile('crm', 'tenant-a');
  const tools = new BackendTools({
    customToolConnectionProfile: {
      findUnique: async ({ where }: any) => where.tenantId_id.tenantId === 'tenant-a' ? savedProfile : null,
    },
  } as unknown as PrismaService);
  const resolved = await tools['profiles'].resolveConnectionProfile('crm', 'tenant-a');
  assert.ok(resolved);
  assert.equal(resolved.baseUrl.href, 'https://8.8.8.8/');
  assert.equal(await tools['profiles'].resolveConnectionProfile('crm', 'tenant-b'), undefined);
  await assert.rejects(
    tools.createConnectionProfile(
      { id: 'internal', displayName: 'Internal', baseUrl: 'https://127.0.0.1/admin' },
      'tenant-a',
    ),
    /ADDRESS_NOT_ALLOWED/,
  );
});

test('any authenticated tenant user can request and approve exact DNS details, including the requester', async () => {
  const { tools, row, approvals, audit } = approvalFixture();
  await assert.rejects(tools.requestPrivateDestinationApproval('atomic', 'tenant-b', 'other-tenant-user'), /CONNECTION_PROFILE_NOT_FOUND/);
  await assert.rejects(tools.approvePrivateDestination('atomic', 'tenant-b', 'other-tenant-user', 'APPROVED'), /CONNECTION_PROFILE_NOT_FOUND/);
  const pending = await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  assert.equal(pending.status, 'PENDING');
  assert.equal(pending.hostname, 'atomic.example.test');
  assert.equal(pending.port, 443);
  assert.deepEqual(pending.addresses, ['172.22.3.203']);
  assert.deepEqual(row.privateDestinationAddresses, ['172.22.3.203']);
  const approved = await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'APPROVED');
  assert.equal(approved.status, 'APPROVED');
  assert.equal(approved.approvedBy, 'profile-owner');
  assert.ok(approved.approvedAt instanceof Date);
  assert.deepEqual(audit.map((entry) => entry.action), ['PRIVATE_DESTINATION_APPROVAL_REQUESTED', 'PRIVATE_DESTINATION_APPROVED']);
  assert.deepEqual(audit.map((entry) => entry.userId), ['profile-owner', 'profile-owner']);
  assert.equal(approvals[0].tenantId, 'tenant-a');
  assert.equal(approvals[0].profileId, 'atomic');
});

test('destination approval can be rejected and revoked while preserving each state in history', async () => {
  const { tools, approvals } = approvalFixture();
  await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  assert.equal((await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'REJECTED')).status, 'REJECTED');
  await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'APPROVED');
  assert.equal((await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'REVOKED')).status, 'REVOKED');
  assert.deepEqual(approvals.map((item) => item.status), ['REJECTED', 'REVOKED']);
});

test('a changed destination address supersedes approval and creates a fresh pending review', async () => {
  const { tools, row, approvals } = approvalFixture();
  await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'APPROVED');
  tools['profiles'].resolvePrivateDestination = async () => ({
    hostname: 'atomic.example.test', port: 443, addresses: ['172.22.3.204'],
  });
  const refreshed = await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  assert.equal(approvals[0].status, 'SUPERSEDED');
  assert.equal(refreshed.status, 'PENDING');
  assert.deepEqual(refreshed.addresses, ['172.22.3.204']);
  assert.deepEqual(row.privateDestinationAddresses, ['172.22.3.204']);
});

test('changing profile hostname invalidates its previous approval and requires a new request', async () => {
  const { tools, row, approvals } = approvalFixture();
  await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'APPROVED');
  await tools.updateConnectionProfile('atomic', {
    baseUrl: 'https://new-atomic.example.test/',
  }, 'tenant-a', 'profile-owner');
  assert.equal(row.baseUrl, 'https://new-atomic.example.test/');
  assert.deepEqual(row.privateDestinationAddresses, []);
  assert.equal(approvals[0].status, 'SUPERSEDED');
});

test('runtime approval is loaded from PostgreSQL for the exact tenant and fails immediately after revocation', async () => {
  const { tools } = approvalFixture();
  await tools.requestPrivateDestinationApproval('atomic', 'tenant-a', 'profile-owner');
  await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'APPROVED');
  const runtimeProfile = await tools['profiles'].resolveConnectionProfile('atomic', 'tenant-a');
  assert.ok(runtimeProfile?.resolvePrivateDestinationApproval);
  assert.deepEqual(await runtimeProfile.resolvePrivateDestinationApproval(runtimeProfile.baseUrl), {
    hostname: 'atomic.example.test', port: 443, addresses: ['172.22.3.203'],
  });
  assert.equal(await tools['profiles'].resolveConnectionProfile('atomic', 'tenant-b'), undefined);
  await tools.approvePrivateDestination('atomic', 'tenant-a', 'profile-owner', 'REVOKED');
  assert.equal(await runtimeProfile.resolvePrivateDestinationApproval(runtimeProfile.baseUrl), undefined);
});
