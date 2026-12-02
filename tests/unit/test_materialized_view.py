from unittest.mock import AsyncMock, MagicMock

import pytest
from google.protobuf.json_format import ParseError
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.call_context import CallContext
from pymilvus.client.grpc_handler import GrpcHandler
from pymilvus.client.prepare import Prepare
from pymilvus.grpc_gen import milvus_pb2
from pymilvus.milvus_client.async_milvus_client import AsyncMilvusClient
from pymilvus.milvus_client.milvus_client import MilvusClient

QUERY = {"collectionName": "events", "filter": "score > 5", "outputFields": ["id", "score"]}


def test_materialized_view_definition():
    request = Prepare.create_materialized_view_request("db", "high", QUERY)
    assert request.query.collection_name == "events"
    assert list(request.query.output_fields) == ["id", "score"]
    assert request.query.filter == "score > 5"
    with pytest.raises(ParseError):
        Prepare.create_materialized_view_request("db", "high", {**QUERY, "exprParams": {}})


def test_materialized_view_rpc(monkeypatch):
    handler = object.__new__(GrpcHandler)
    handler._stub = MagicMock()
    handler._stub.CreateMaterializedView.return_value = milvus_pb2.CreateMaterializedViewResponse(
        materialized_view_id=78, materialized_view_name="high"
    )
    handler._stub.DropMaterializedView.return_value = milvus_pb2.DropMaterializedViewResponse()
    client = object.__new__(MilvusClient)
    monkeypatch.setattr(client, "_get_connection", lambda: handler)
    monkeypatch.setattr(client, "_generate_call_context", lambda **kwargs: CallContext("db"))
    assert client.create_materialized_view("high", QUERY, timeout=3) == {
        "materialized_view_id": 78,
        "materialized_view_name": "high",
    }
    client.drop_materialized_view("high")
    assert handler._stub.CreateMaterializedView.call_args.args[0].db_name == "db"
    assert handler._stub.DropMaterializedView.call_args.args[0].materialized_view_name == "high"


@pytest.mark.asyncio
async def test_async_materialized_view_rpc(monkeypatch):
    handler = object.__new__(AsyncGrpcHandler)
    handler._async_stub = AsyncMock()
    handler._async_stub.CreateMaterializedView.return_value = (
        milvus_pb2.CreateMaterializedViewResponse(
            materialized_view_id=78, materialized_view_name="high"
        )
    )
    handler._async_stub.DropMaterializedView.return_value = (
        milvus_pb2.DropMaterializedViewResponse()
    )
    client = object.__new__(AsyncMilvusClient)
    monkeypatch.setattr(client, "_get_connection", AsyncMock(return_value=handler))
    monkeypatch.setattr(client, "_generate_call_context", lambda **kwargs: CallContext("db"))
    assert (await client.create_materialized_view("high", QUERY))["materialized_view_id"] == 78
    await client.drop_materialized_view("high")
    assert handler._async_stub.DropMaterializedView.call_args.args[0].db_name == "db"
