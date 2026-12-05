%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%    nguyenpandaReport CLASS     %%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{nguyenpandaReport}[
    2026/06/21 "nguyenpandaReport"
    LaTeX template for report/research diary was created by Ha Tuong Nguyen 
    (a.k.a nguyenpanda) for my research progress updates 
    at Ho Chi Minh City University of Technology. 
    Feel free to use it if you would like. 
    If you think it looks ugly, then f your damn opinion.
    Email: hatuongnguyen0107@gmail.com | 
    Github: https://github.com/nguyenpanda
]

%%% Argument package
\RequirePackage{kvoptions}
    \SetupKeyvalOptions{
        family=panda,
        prefix=panda@
    }

    \DeclareBoolOption[false]{defaultfont}
    \DeclareBoolOption[false]{draft}

% Pass all unknown options to article
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessKeyvalOptions*
\ProcessOptions\relax

\ifpanda@draft
    \message{*** DRAFT MODE ACTIVE: Default fonts will be used ***}
\else
    \message{*** PRODUCTION MODE: Font loading will follow defaultfont option ***}
\fi
% Paper size A4
\LoadClass[a4paper]{report}

% ------------------------------------------------------------------
% Language and Encoding
% ------------------------------------------------------------------
\RequirePackage{iftex}
\ifPDFTeX
    \RequirePackage[utf8]{inputenc}       % Input encoding
    \RequirePackage[T5]{fontenc}          % Output font encoding
\else
    % LuaLaTeX and XeLaTeX handle UTF-8 natively
\fi
\RequirePackage[english]{babel}       % Language

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%        PACKAGES        %%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%% Layout and Spacing
\RequirePackage{geometry}             % Page layout
    \geometry{a4paper, margin=1in, headheight=15pt}

    \if@twocolumn
        \geometry{
            a4paper,
            top=2cm,
            bottom=2.5cm,
            left=1cm,
            right=1cm,
            headheight=15pt
        }
        \setlength{\columnsep}{0.33in}
    \else
        \geometry{
            a4paper,
            top=1in,
            bottom=1in,
            left=1in,
            right=1in,
            headheight=15pt
        }
    \fi

\RequirePackage{setspace}             % Line spacing
    \if@twocolumn
        \setstretch{1.1}
    \else
        \setstretch{1.5}
    \fi

\RequirePackage{indentfirst}          % Indent first paragraph
\RequirePackage{placeins}             % Prevent floats from escaping sections
\RequirePackage{enumitem}
    \setlist[itemize]{leftmargin=*}
\RequirePackage{microtype}
\RequirePackage{chngcntr}
    \counterwithout{section}{chapter}
    \setcounter{secnumdepth}{3}       % Subsubsection counter (x.x.x)
    \setcounter{tocdepth}{3}          % Subsubsection in TOC

%%% Math and Symbols
\RequirePackage{amsmath}
\RequirePackage{amssymb}
\RequirePackage{amsthm}
	\newtheorem{theorem}{Theorem}
    \newtheorem{lemma}{Lemma}

    \theoremstyle{definition}
    \newtheorem{definition}{Definition}

    \theoremstyle{remark}
    \newtheorem{remark}{Remark}

%%% Graphic & Drawing
\RequirePackage{graphicx}
    \graphicspath{
        {media/},
    }
\RequirePackage{tikz}
\RequirePackage{tcolorbox}
    \tcbuselibrary{skins, breakable}

%%% Color
\RequirePackage{xcolor}
    \definecolor{lightgray}{RGB}{230,230,230}
    \definecolor{linkblue}{RGB}{0,102,255}
    \definecolor{hcmutlb}{RGB}{20, 136, 219}
    \definecolor{hcmutdb}{RGB}{3, 43, 145}
    \definecolor{codegreen}{rgb}{0,0.6,0}
    \definecolor{codegray}{rgb}{0.5,0.5,0.5}
    \definecolor{codepurple}{rgb}{0.58,0,0.82}
    \definecolor{backcolour}{rgb}{0.95,0.95,0.95}
    \definecolor{keywordmagenta}{rgb}{0.8,0,0.8}

%%% Text & Font
\RequirePackage{anyfontsize}
\RequirePackage{mfirstuc}   % Text manipulate
\RequirePackage{lmodern}    % Latin Modern font (for fallback)

\ifTUTeX % This handles both XeTeX and LuaTeX in modern LaTeX
    \RequirePackage{fontspec}
    \newcommand{\fontDir}{font}

    \ifpanda@defaultfont
        \message{*** DEBUG: Using default fonts (Latin Modern) ***}
        \setmainfont{Latin Modern Roman}
        \newcommand{\bernoru}{\rmfamily}
        \newcommand{\worksans}{\rmfamily}
        \newcommand{\jetbrains}{\ttfamily}
    \else
        \message{*** DEBUG: Attempting to load custom fonts from \fontDir ***}
        \IfFileExists{\fontDir/BernoruSemiCondensed/static/BernoruSemiCondensed-Regular.otf}{
            \message{*** DEBUG: Found Bernoru ***}
            \newfontfamily\bernoru[
                Path = \fontDir/BernoruSemiCondensed/static/,
                UprightFont = *-Regular,
                Extension = .otf,
            ]{BernoruSemiCondensed}
        }{
            \message{*** DEBUG: Bernoru NOT found, falling back ***}
            \newcommand{\bernoru}{\rmfamily}
        }

        \IfFileExists{\fontDir/WorkSans/static/WorkSans-Regular.ttf}{
            \message{*** DEBUG: Found WorkSans ***}
            \setmainfont[
                Path = \fontDir/WorkSans/static/,
                UprightFont = *-Regular,
                BoldFont = *-Bold,
                ItalicFont = *-Italic,
                BoldItalicFont = *-BoldItalic,
                Extension = .ttf,
            ]{WorkSans}
            \newcommand{\worksans}{\rmfamily}
        }{
            \message{*** DEBUG: WorkSans NOT found, falling back ***}
            \setmainfont{Latin Modern Roman}
            \newcommand{\worksans}{\rmfamily}
        }

        \IfFileExists{\fontDir/JetBrainsMono/static/JetBrainsMono-Regular.ttf}{
            \message{*** DEBUG: Found JetBrainsMono ***}
            \newfontfamily\jetbrains[
                Path = \fontDir/JetBrainsMono/static/,
                UprightFont = *-Regular,
                BoldFont = *-Bold,
                ItalicFont = *-Italic,
                BoldItalicFont = *-BoldItalic,
                Extension = .ttf,
            ]{JetBrainsMono}
        }{
            \message{*** DEBUG: JetBrainsMono NOT found, falling back ***}
            \newcommand{\jetbrains}{\ttfamily}
        }
    \fi
\else
    \newcommand{\worksans}{\sffamily}
    \newcommand{\bernoru}{\sffamily}
    \newcommand{\jetbrains}{\ttfamily}
\fi

%%% Other packages
\RequirePackage{lipsum}               % Dummy text
\RequirePackage{emoji}                % Emoji support
\RequirePackage{array}
\RequirePackage{booktabs}             % Nicer tables
\RequirePackage{caption}              % Caption customization
    \captionsetup[table]{font=small, skip=5pt, justification=centering}
\RequirePackage{fancyhdr}             % Header/footer
\RequirePackage{lastpage}             % For referencing last page

% ------------------------------------------------------------------
% Code Listings
% ------------------------------------------------------------------
\RequirePackage{nguyenpandaCode}

% ------------------------------------------------------------------
% References and Citations
% ------------------------------------------------------------------
\RequirePackage{csquotes}
\RequirePackage[
    backend=bibtex,
    style=ieee,
    sorting=none
]{biblatex}
\RequirePackage{url}                  % URL formatting

% ------------------------------------------------------------------
% Hyperlinks
% ------------------------------------------------------------------
\RequirePackage[
    colorlinks=true,
    linkcolor=black,
    citecolor=blue,
    urlcolor=blue,
    filecolor=blue,
]{hyperref}
	\hypersetup{pdfborder=0 0 0}
\RequirePackage{cleveref}             % Smart references

% ------------------------------------------------------------------
% Utility Commands
% ------------------------------------------------------------------

\newcommand{\todo}[1]{%
    \ifthenelse{\equal{#1}{}}%
        {\textbf{\textcolor{red}{[TODO: NGUYENPANDA]}}}
        {\textbf{\textcolor{red}{[TODO: #1]}}}
}

% Month name macro
\newcommand{\Month}{
    \ifcase \the\month
    \or January
    \or February
    \or March
    \or April
    \or May
    \or June
    \or July
    \or August
    \or September
    \or October
    \or November
    \or December
    \fi
}

% Cover page customization commands
\newcommand{\@ocoverType}{Research Diary}
\newcommand{\coverType}[1]{\renewcommand{\@ocoverType}{#1}}

\newcommand{\@ocoverAuthor}{Author Name}
\newcommand{\coverAuthor}[1]{\renewcommand{\@ocoverAuthor}{#1}}

\newcommand{\@ocoverEmail}{example@email.com}
\newcommand{\coverEmail}[1]{\renewcommand{\@ocoverEmail}{#1}}

\newcommand{\@ocoverTitle}{Report Title}
\newcommand{\coverTitle}[1]{\renewcommand{\@ocoverTitle}{#1}}

\newcommand{\@oreportPlace}{Ho Chi Minh City}
\newcommand{\reportPlace}[1]{\renewcommand{\@oreportPlace}{#1}}

\newcommand{\@oreportTime}{\Month\ \the\year}
\newcommand{\reportTime}[1]{\renewcommand{\@oreportTime}{#1}}

\newcommand{\@ocoverHeader}{Cover Header}
\newcommand{\coverHeader}[1]{\renewcommand{\@ocoverHeader}{#1}}

\newcommand{\@ocoverImage}{logo/nguyenpanda.png}
\newcommand{\coverImage}[1]{\renewcommand{\@ocoverImage}{#1}}
\newcommand{\@ocoverImageHeight}{0.1\textheight}
\newcommand{\coverImageHeight}[1]{\renewcommand{\@ocoverImageHeight}{#1}}
\newcommand{\@ocoverImageSkip}{5\baselineskip}
\newcommand{\coverImageSkip}[1]{\renewcommand{\@ocoverImageSkip}{#1}}

% ------------------------------------------------------------------
% Cover Page Template
% ------------------------------------------------------------------
\def\coverpage{
    \if@twocolumn
        \@restonecoltrue\onecolumn
    \else
        \@restonecolfalse
    \fi
    \thispagestyle{empty}

    \vspace*{-3\baselineskip}
    \begin{center}
        {\Large \worksans \@ocoverHeader} 
        \\[\@ocoverImageSkip]
        \includegraphics[width=0.9\textwidth, height=\@ocoverImageHeight, keepaspectratio]{\@ocoverImage} 
        \\[\@ocoverImageSkip]
        
        \begin{tabular}{c}
            \textbf{\LARGE \worksans \@ocoverType} \\
            {} \\
            {} \\
            \midrule \\
            \textbf{\Huge \parbox[c]{0.8\linewidth}{\centering \worksans \@ocoverTitle}} \\
            {} \\
            \bottomrule
            {} \\
            {} \\
            \textbf{\Large \worksans \@ocoverAuthor} \\
            {\large \worksans \href{mailto:\@ocoverEmail}{\@ocoverEmail}} \\
        \end{tabular}

        \vfill
        \worksans \MakeUppercase{\@oreportPlace, \@oreportTime}
    \end{center}

    \clearpage
    \if@restonecol\twocolumn\fi
}
