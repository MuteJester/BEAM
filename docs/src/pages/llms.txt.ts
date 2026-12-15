import type { APIRoute } from 'astro';
import { SITE, SUMMARY, markdownUrl, sections } from '../llms';

export const GET: APIRoute = async () => {
	const { sections: all } = await sections();
	const lines = [
		`# BEAM`,
		'',
		`> ${SUMMARY}`,
		'',
		'Every page below is plain Markdown. To write code with BEAM, start with the API index; to understand a result, read the guide for it.',
		'',
		'## API',
		'',
		`- [API index](${SITE}llms-api.txt): every public class, method and function with its signature and one line on what it does; also returned by \`BEAM.llms_txt()\` in the installed package`,
		'',
	];
	for (const s of all) {
		lines.push(`## ${s.label}`, '');
		for (const p of s.pages) lines.push(`- [${p.data.title}](${markdownUrl(p)}): ${p.data.description ?? ''}`);
		lines.push('');
	}
	lines.push('## Optional', '', `- [Every page in full](${SITE}llms-full.txt): the whole documentation as plain text, with each example's code and recorded output`, '');
	return new Response(lines.join('\n'), { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
};
