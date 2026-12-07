"""Workflow for listing archive files."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from binance_datatool.archive import ArchiveClient
from binance_datatool.common.path import validate_interval

from .results import ListFilesResult, SymbolListFilesResult

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from binance_datatool.archive import ArchiveFile
    from binance_datatool.common import DataFrequency, DataType, MarketType


def filter_files_by_period(
    files: Sequence[ArchiveFile],
    start: date | None,
    end: date | None,
) -> list[ArchiveFile]:
    """Keep archive files whose partition period overlaps ``[start, end]``.

    Args:
        files: Archive files to filter, in listing order.
        start: Inclusive lower date bound, or ``None`` for no lower bound.
        end: Inclusive upper date bound, or ``None`` for no upper bound.

    Returns:
        Files whose daily or monthly partition overlaps the requested range.
        A monthly file is kept when any day of its month falls in the range.
    """
    if start is None and end is None:
        return list(files)

    kept: list[ArchiveFile] = []
    for archive_file in files:
        first_day, last_day = archive_file.period
        if start is not None and last_day < start:
            continue
        if end is not None and first_day > end:
            continue
        kept.append(archive_file)
    return kept


class ArchiveListFilesWorkflow:
    """Workflow for listing archive files under one or more symbol directories.

    Fetches file metadata concurrently via :class:`ArchiveClient` while
    preserving the caller-provided symbol order and isolating per-symbol
    failures so that one bad symbol does not abort the entire batch.
    """

    def __init__(
        self,
        market_type: MarketType,
        data_freq: DataFrequency,
        data_type: DataType,
        symbols: Sequence[str],
        interval: str | None = None,
        progress_bar: bool = False,
        client: ArchiveClient | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> None:
        """Initialize the workflow.

        Args:
            market_type: Market type to query.
            data_freq: Partition frequency.
            data_type: Dataset type.
            symbols: Symbols to list, preserving caller order.
            interval: Interval directory for kline-class data types.
            progress_bar: Whether to render an interactive tqdm progress bar.
            client: Optional pre-configured archive client.
            start: Optional inclusive lower bound on file partition dates.
            end: Optional inclusive upper bound on file partition dates.

        Raises:
            ValueError: If the interval does not match the data type or
                ``start`` is later than ``end``.
        """
        validate_interval(data_type, interval)
        if start is not None and end is not None and start > end:
            msg = f"start date {start} is later than end date {end}"
            raise ValueError(msg)

        self.market_type = market_type
        self.data_freq = data_freq
        self.data_type = data_type
        self.symbols = list(symbols)
        self.interval = interval
        self.progress_bar = progress_bar
        self.client = client or ArchiveClient()
        self.start = start
        self.end = end

    async def run(self) -> ListFilesResult:
        """Execute the workflow and return per-symbol file results.

        Returns:
            Aggregate result whose ``per_symbol`` list preserves the
            caller-provided symbol order.
        """
        logger.info(
            "listing {} symbols for market_type={} data_freq={} data_type={} interval={} "
            "start={} end={}",
            len(self.symbols),
            self.market_type.value,
            self.data_freq.value,
            self.data_type.value,
            self.interval,
            self.start,
            self.end,
        )

        outcomes = await self.client.list_symbol_files_batch(
            self.market_type,
            self.data_freq,
            self.data_type,
            self.symbols,
            self.interval,
            progress_bar=self.progress_bar,
        )
        per_symbol = [
            SymbolListFilesResult(
                symbol=symbol,
                files=filter_files_by_period(files, self.start, self.end),
                error=error,
            )
            for symbol, (files, error) in outcomes.items()
        ]
        result = ListFilesResult(per_symbol=per_symbol)
        logger.info(
            "listed files: requested_symbols={} successful_symbols={} failed_symbols={} "
            "total_remote_files={}",
            result.requested_symbols,
            result.successful_symbols,
            result.failed_symbols,
            result.total_remote_files,
        )
        return result
