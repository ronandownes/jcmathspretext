<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">
  <xsl:import href="core/pretext-html.xsl"/>

  <!-- Keep the standard book navigation. The title page leads into the first activity. -->
  <xsl:template match="book/frontmatter/titlepage">
    <div class="book-cover-intro" style="display:flex;flex-wrap:wrap;align-items:center;gap:1.75rem;margin:1.25rem 0 2rem">
      <img src="{$external-directory}junior-cycle-cover.jpg"
           alt="Cover of {$document-root/title}"
           style="width:min(16rem,70%);height:auto;box-shadow:0 2px 8px #0003"/>
      <div style="flex:1 1 14rem">
        <h2 class="heading"><span class="title"><xsl:apply-templates select="$document-root" mode="title-full"/></span></h2>
        <p>Written by <xsl:value-of select="$bibinfo/author/personname"/><br/>
          <xsl:value-of select="$bibinfo/credit[role]/role"/><xsl:text> </xsl:text><xsl:value-of select="$bibinfo/credit[role]/entity"/>
        </p>
        <p>One whole potato is on the table. We need nine for dinner.</p>
        <p><a class="internal">
          <xsl:attribute name="href"><xsl:apply-templates select="id('num-counting')" mode="url"/></xsl:attribute>
          <xsl:text>Start counting</xsl:text>
        </a></p>
      </div>
    </div>
  </xsl:template>
</xsl:stylesheet>
