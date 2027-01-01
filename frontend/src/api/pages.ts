import { useInfiniteQuery } from "@tanstack/react-query";

export type Page<T> = { items: T[]; total: number; offset: number };

/** Read a paginated list; `items` holds every page loaded so far. */
export function usePages<T>(
  queryKey: string[],
  fetchPage: (offset: number) => Promise<Page<T>>,
  { enabled = true } = {},
) {
  const query = useInfiniteQuery({
    queryKey,
    queryFn: ({ pageParam }) => fetchPage(pageParam),
    enabled,
    initialPageParam: 0,
    getNextPageParam: ({ offset, items, total }) =>
      items.length > 0 && offset + items.length < total ? offset + items.length : undefined,
  });
  return {
    ...query,
    items: query.data?.pages.flatMap((page) => page.items) ?? [],
    total: query.data?.pages[0]?.total ?? 0,
  };
}
