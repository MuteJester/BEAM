/**
 * Every page again as plain Markdown, at its own address plus `index.html.md`
 * (the llmstxt.org convention), so an assistant can read one page without the
 * site around it. /llms.txt links to these.
 */
import type { APIRoute, GetStaticPaths } from 'astro';
import { plain, sections, url } from '../../llms';

export const getStaticPaths: GetStaticPaths = async () => {
	const { home, sections: all } = await sections();
	const pages = [...(home ? [home] : []), ...all.flatMap((s) => s.pages)];
	return pages.map((page) => ({
		params: { slug: page.id === 'index' ? undefined : page.id },
		props: { page },
	}));
};

export const GET: APIRoute = ({ props }) => {
	const page = props.page;
	const text = `# ${page.data.title}\n\nURL: ${url(page)}\n\n> ${page.data.description ?? ''}\n\n${plain(page)}\n`;
	return new Response(text, { headers: { 'Content-Type': 'text/markdown; charset=utf-8' } });
};
