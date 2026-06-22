"""
Repository pattern -- one typed repo class per ORM model.
Agents never write SQL directly; they call repo methods.
"""

from __future__ import annotations

from typing import Any, Generic, Type, TypeVar
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.models import Base

T = TypeVar("T", bound=Base)


class BaseRepository(Generic[T]):
    def __init__(self, session: AsyncSession, model: Type[T]) -> None:
        self._session = session
        self._model = model

    async def get(self, id: str) -> T | None:
        return await self._session.get(self._model, id)

    async def list(self, **filters: Any) -> list[T]:
        stmt = select(self._model)
        for attr, value in filters.items():
            stmt = stmt.where(getattr(self._model, attr) == value)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def add(self, obj: T) -> T:
        self._session.add(obj)
        await self._session.flush()
        return obj

    async def delete(self, id: str) -> None:
        obj = await self.get(id)
        if obj:
            await self._session.delete(obj)


# Typed aliases -- import these in agents
from src.database.models import (
    Dataset, Analysis, AgentRun, AgentMessage,
    EDAResult, LeakageReport, Experiment, Model,
    Evaluation, Recommendation, Plot,
)


class DatasetRepository(BaseRepository[Dataset]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Dataset)

    async def get_by_fingerprint(self, sha256: str) -> Dataset | None:
        result = await self._session.execute(
            select(Dataset).where(Dataset.fingerprint_sha256 == sha256)
        )
        return result.scalar_one_or_none()


class AnalysisRepository(BaseRepository[Analysis]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Analysis)


class AgentRunRepository(BaseRepository[AgentRun]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, AgentRun)


class AgentMessageRepository(BaseRepository[AgentMessage]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, AgentMessage)


class EDAResultRepository(BaseRepository[EDAResult]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, EDAResult)


class LeakageReportRepository(BaseRepository[LeakageReport]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, LeakageReport)


class ExperimentRepository(BaseRepository[Experiment]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Experiment)


class ModelRepository(BaseRepository[Model]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Model)


class EvaluationRepository(BaseRepository[Evaluation]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Evaluation)


class RecommendationRepository(BaseRepository[Recommendation]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Recommendation)


class PlotRepository(BaseRepository[Plot]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Plot)
