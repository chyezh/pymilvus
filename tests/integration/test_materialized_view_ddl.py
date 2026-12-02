"""Run against MILVUS_MATERIALIZED_VIEW_URI with an optional admin MILVUS_TOKEN."""

import os
from uuid import uuid4

import grpc
import pytest
from pymilvus import AsyncMilvusClient, DataType, MilvusClient
from pymilvus.exceptions import MilvusException

URI = os.environ.get("MILVUS_MATERIALIZED_VIEW_URI")
TOKEN = os.environ.get("MILVUS_TOKEN", "")
pytestmark = pytest.mark.skipif(not URI, reason="MILVUS_MATERIALIZED_VIEW_URI is not configured")


@pytest.fixture
def tables():
    client = MilvusClient(uri=URI, token=TOKEN, timeout=15)
    source = "events_" + uuid4().hex
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("score", DataType.INT64)
    schema.add_field("v", DataType.FLOAT_VECTOR, dim=2)
    client.create_collection(source, schema=schema, num_shards=2)
    try:
        yield client, source, source + "_high"
    finally:
        if client.has_collection(source):
            for alias in client.list_aliases(source)["aliases"]:
                client.drop_alias(alias)
        client.drop_collection(source)
        client.close()


@pytest.mark.asyncio
async def test_create_drop_materialized_view(tables):
    client, source, target = tables
    alias = source + "_alias"
    client.create_alias(source, alias)
    client.create_partition(source, "early")
    query = {"collectionName": alias, "filter": "score >= 5", "outputFields": ["id", "v"]}
    result = client.create_materialized_view(target, query)
    assert result["materialized_view_name"] == target
    desc = client.describe_collection(target)
    assert desc["collection_id"] == result["materialized_view_id"]
    assert desc["is_materialized_view"]
    assert desc["num_shards"] == 2
    assert [f["name"] for f in desc["fields"]] == ["id", "v"]
    assert set(client.list_partitions(target)) == {"_default", "early"}
    client.create_partition(source, "late")
    assert "late" in client.list_partitions(target)
    client.drop_partition(source, "late")
    assert "late" not in client.list_partitions(target)
    canonical = {**query, "collectionName": source}
    async_client = AsyncMilvusClient(uri=URI, token=TOKEN, timeout=15)
    try:
        assert await async_client.create_materialized_view(target, canonical) == result
        with pytest.raises(MilvusException):
            await async_client.create_materialized_view(
                target, {**canonical, "filter": "score < 0"}
            )
        with pytest.raises(MilvusException):
            client.drop_collection(target)
        with pytest.raises(MilvusException):
            client.drop_materialized_view(source)
        target_alias = target + "_alias"
        client.create_alias(target, target_alias)
        with pytest.raises(MilvusException):
            client.drop_materialized_view(target_alias)
        await async_client.drop_materialized_view(target)
        await async_client.drop_materialized_view(target)
        assert not client.has_collection(target)
        assert not client.has_collection(target_alias)
        replacement = client.create_materialized_view(target, canonical)
        assert replacement["materialized_view_id"] != result["materialized_view_id"]
        client.drop_alias(alias)
        client.drop_collection(source)
        assert not client.has_collection(target)
    finally:
        await async_client.close()


@pytest.mark.skipif(not TOKEN, reason="requires an admin token and server-side authorization")
def test_source_query_grant_and_independent_target_privileges(tables):
    client, source, target = tables
    role = "role_" + uuid4().hex[:16]
    user = "user_" + uuid4().hex[:16]
    password = uuid4().hex
    client.create_role(role)
    client.create_user(user, password)
    try:
        client.grant_role(user, role)
        client.grant_privilege_v2(role, "CreateMaterializedView", "*", db_name="default")
        query = {"collectionName": source, "outputFields": ["id"]}
        creator = MilvusClient(uri=URI, token=f"{user}:{password}", timeout=15)
        try:
            with pytest.raises(MilvusException):
                creator.create_materialized_view(target, query)
            client.grant_privilege_v2(role, "Query", source, db_name="default")
            creator.create_materialized_view(target, query)
            with pytest.raises(grpc.RpcError) as denied:
                creator.drop_materialized_view(target)
            assert denied.value.code() == grpc.StatusCode.PERMISSION_DENIED
            client.revoke_privilege_v2(role, "Query", source, db_name="default")
            with pytest.raises(MilvusException):
                creator.create_materialized_view(target, query)
            client.grant_privilege_v2(role, "DropMaterializedView", target, db_name="default")
            creator.drop_materialized_view(target)
        finally:
            creator.close()
    finally:
        client.drop_user(user)
        client.drop_role(role, force_drop=True)


def test_materialized_view_admission_and_source_dependencies(tables):
    client, source, target = tables
    query = {"collectionName": source, "filter": "score > 0", "outputFields": ["id", "v"]}
    for invalid in (
        {**query, "outputFields": ["score"]},
        {**query, "outputFields": ["id", "id"]},
        {**query, "filter": "missing > 0"},
        {**query, "collectionName": source + "_missing"},
    ):
        with pytest.raises(MilvusException):
            client.create_materialized_view(target, invalid)
        assert not client.has_collection(target)

    client.create_materialized_view(target, query)
    with pytest.raises(MilvusException):
        client.create_materialized_view(target + "_nested", {**query, "collectionName": target})
    row = {"id": 1, "v": [1.0, 2.0]}
    for operation in (
        lambda: client.insert(target, [row]),
        lambda: client.upsert(target, [row]),
        lambda: client.delete(target, ids=[1]),
        lambda: client.create_partition(target, "forbidden"),
        lambda: client.drop_partition(target, "_default"),
        lambda: client.alter_collection_field(target, "v", {"mmap.enabled": True}),
        lambda: client.alter_collection_properties(target, {"collection.ttl.seconds": 30}),
        lambda: client.add_collection_field(target, "extra", DataType.INT64, nullable=True),
        lambda: client.rename_collection(target, target + "_renamed"),
        lambda: client.truncate_collection(source),
        lambda: client.drop_collection_field(source, "score"),
    ):
        with pytest.raises(MilvusException):
            operation()
    client.add_collection_field(source, "extra", DataType.VARCHAR, max_length=16, nullable=True)
    client.alter_collection_field(source, "extra", {"max_length": 32})
    # Source DML still reaches normal row validation while a view consumes its WAL.
    with pytest.raises(MilvusException):
        client.insert(source, [{"id": 1, "score": 1, "v": [1.0]}])
    client.insert(source, [{"id": 1, "score": 1, "v": [1.0, 2.0]}])
    client.drop_collection_field(source, "extra")
    assert client.create_materialized_view(target, query)["materialized_view_id"] > 0
